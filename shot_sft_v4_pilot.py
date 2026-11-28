"""Cost-gated Trajectory SFT pilot from clean v4 one-shot trajectories.

``plan`` is offline and is the default. Cloud mutations require both a named
phase and ``--execute``. Run phases in order, inspecting each result:

    .venv/bin/python shot_sft_v4_pilot.py plan
    .venv/bin/python shot_sft_v4_pilot.py migrate-audit
    .venv/bin/python shot_sft_v4_pilot.py dataset --execute
    .venv/bin/python shot_sft_v4_pilot.py baseline --execute
    .venv/bin/python shot_sft_v4_pilot.py status
    .venv/bin/python shot_sft_v4_pilot.py migrate-pilot-budget
    .venv/bin/python shot_sft_v4_pilot.py pilot --execute

The dataset has v4 RL train trajectories with native reward >= 0.78 and a
disjoint guarded-v9 test evaluation as its heldout split. ``baseline`` runs
zero optimizer steps and requires complete heldout loss before ``pilot`` may
submit 20 SFT updates. No phase promotes or deploys a checkpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "shot_sft_source_audit.json"
IMPORT_AUDIT = ROOT / "shot_sft_dataset_import_audit.json"
STATE = ROOT / ".trajectory-shot-sft-v4-pilot-state.json"
ORG = "sf-hackathon"
AGENT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
V4_RUN = "trn_189a30e22e514d4585641b085ca1e786"
V4_SPEC = "bm_c3a3af873c7342249af5543f97fc0d77"
HELDOUT_EVAL = "evr_510b48b98d3b45b98d959d870c7dd51a"
HELDOUT_SPEC = "bm_d49535d145e6476089df3d2bcb9ff03c"
PARENT_RUN = "trn_6ccf4637e4cf4695a86fa98d10de3278"
PARENT_STEP = 49
PARENT_CHECKPOINT = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
THRESHOLD = 0.78
NATIVE_ELIGIBLE_TRAIN = 11737
IMPORTED_TRAIN = 11726
MISSING_FROM_IMPORT = NATIVE_ELIGIBLE_TRAIN - IMPORTED_TRAIN
EXISTING_DATASET = "dset_a17f586721ce6fe0c995996f921fdd3b"
EXISTING_TRAIN_OPERATION = "dso_ca839b53df1c43ab5676416d283e86bd"
LEGACY_PLAN_HASH = "06a7372d4e62cc0ccb79be2eac164fa3eb6fa37715a04e3c5639c1d6f24982df"
LEGACY_AUDIT_SHA256 = "2c3c83d7bbf0a5cea2c8bd36c3ac5ecda0fe47b0d6e8364c3a38e0fd5a6b82f9"
PRE_BUDGET_PLAN_HASH = "704d2528ed6b2a41aae3374368db13743b097795676efa2de50655bc7155b979"
BASELINE_RUN_ID = "trn_7a9c5206ed11476a8d15aaaffdaf4a54"
HELDOUT_OPERATION = "dso_9bac40b47bb82ba36eaf8f697b224f33"
STEPS = 20
BASELINE_BATCH = 16
PILOT_BATCH = 4
MAX_TOKENS_PER_TURN = 4096
LEARNING_RATE = 5e-6
DATASET_NAME = "eight-ball-v4-clean-shot-sft-pilot-v1"
BASELINE_OPTIONS = {"num_steps": 0, "batch_size": BASELINE_BATCH,
                    "max_tokens_per_turn": MAX_TOKENS_PER_TURN,
                    "val_enabled": True}
PILOT_OPTIONS = {"num_steps": STEPS, "batch_size": PILOT_BATCH,
                 "max_tokens_per_turn": MAX_TOKENS_PER_TURN,
                 "learning_rate": LEARNING_RATE, "val_enabled": True,
                 "val_interval_steps": STEPS}

# The bundled SDK pricing guide lists $2.0544/M Qwen3.6-35B-A3B train tokens.
# The live zero-step baseline recorded 4,194,272 tokens_per_batch at batch 16.
# SFT's budget is model context x batch, not max_tokens_per_turn x batch.
# Heldout passes are estimated separately at the 4,096 turn cap.
TRAIN_USD_PER_M_TOKENS = 2.0544
RECORDED_BASELINE_TOKENS_PER_BATCH = 4_194_272
CONTEXT_TOKENS_PER_EXAMPLE = RECORDED_BASELINE_TOKENS_PER_BATCH // BASELINE_BATCH
BASELINE_ALLOWANCE_USD = 25.0
PILOT_ALLOWANCE_USD = 75.0
STARTING_CREDITS_USD = 1000.0  # User-reported, not a verified wallet balance.
MIN_POSTED_USD = 482.43  # Latest local historical snapshot; fail if billing regresses.
UNSETTLED_RESERVE_USD = 75.0
FUTURE_EVAL_RESERVE_USD = 100.0
RETAINED_MARGIN_USD = 150.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_audit() -> tuple[dict, str, int]:
    raw = AUDIT.read_bytes()
    report = json.loads(raw)
    _require(report.get("version") == "shot-sft-source-audit-v1",
             "Source audit version changed")
    v4 = report.get("sources", {}).get("v4", {})
    _require(v4.get("run_id") == V4_RUN and v4.get("bench_id") == V4_SPEC,
             "Source audit v4 run/spec differs from pinned provenance")
    _require(v4.get("run_status") == "cancelled" and
             v4.get("reward_threshold") == THRESHOLD and
             v4.get("threshold_eligible_members") == NATIVE_ELIGIBLE_TRAIN and
             v4.get("threshold_distinct_task_ids", 0) >= 3000,
             "Source audit v4 eligibility or breadth changed")
    _require(v4.get("native_endings", {}).get("ENV_DONE") ==
             v4.get("graded_env_done") and
             v4.get("threshold_phase_examples") == {"regular": NATIVE_ELIGIBLE_TRAIN},
             "Source audit v4 ending/phase gate failed")
    _require(v4.get("threshold_reward_values") ==
             {"0.78": 11465, "0.82": 25, "1.0": 247},
             "Source audit v4 clean-reward buckets changed")
    _require(all(sample.get("system_prompt_exact_match") is True for sample in
                 v4.get("samples", {}).values()) and
             {"called_pot", "multi_pot", "win"}.issubset(v4.get("samples", {})),
             "Source audit v4 prompt/clean-reward samples are incomplete")
    replay = v4.get("guarded_replay_sample", {})
    _require(replay.get("sample_size") == 120 and
             replay.get("guarded_clean_success_count") == 120 and
             replay.get("exact_native_reward_match_count") == 120 and
             replay.get("replay_error_counts") == {},
             "Guarded replay sample did not pass every clean-success check")
    overlap = report.get("physical_geometry_overlap", {})
    _require(all(value == 0 for value in
                 overlap.get("v4_selected_vs_holdout_geometry", {}).values()) and
             {"v4_test", "v9_test", "league_v4_test_openings"}.issubset(
                 overlap.get("v4_selected_vs_holdout_geometry", {})),
             "Source audit found missing or overlapping heldout geometry")
    heldout = report.get("heldout_v9_step49_eval", {})
    _require(heldout.get("eval_run_id") == HELDOUT_EVAL and
             heldout.get("bench_id") == HELDOUT_SPEC and
             heldout.get("status") == "completed" and
             heldout.get("split") == "test" and
             heldout.get("reward_threshold") == THRESHOLD and
             heldout.get("parent_checkpoint_id") == PARENT_CHECKPOINT and
             heldout.get("selected_task_count") == 1200 and
             heldout.get("distinct_graded_task_ids") == 1200 and
             heldout.get("native_attempts") == 1200 and
             heldout.get("graded_env_done") == 1200 and
             heldout.get("native_endings") == {"ENV_DONE": 1200},
             "Heldout eval audit is absent or differs from pinned provenance")
    count = heldout.get("threshold_eligible_members")
    _require(isinstance(count, int) and 100 <= count <= 1200,
             "Heldout eval eligible count is missing or implausible")
    _require(heldout.get("threshold_distinct_task_ids") == count and
             overlap["v4_selected_vs_holdout_geometry"]["v9_test"] == 0,
             "Heldout eval has repeated tasks or overlaps v4 training geometry")
    return report, hashlib.sha256(raw).hexdigest(), count


def read_import_audit() -> tuple[dict, str]:
    raw = IMPORT_AUDIT.read_bytes()
    report = json.loads(raw)
    rows = report.get("missing_trajectory_rows", [])
    ids = [row.get("trajectory_id") for row in rows]
    tasks = {row.get("task_id") for row in rows}
    _require(report.get("version") == "shot-sft-dataset-import-audit-v1" and
             report.get("source_training_run_id") == V4_RUN and
             report.get("source_run_status") == "cancelled" and
             report.get("dataset_id") == EXISTING_DATASET and
             report.get("dataset_operation_id") == EXISTING_TRAIN_OPERATION and
             report.get("dataset_status_at_audit") == "draft" and
             report.get("dataset_heldout_member_count_at_audit") == 0 and
             report.get("native_reward_threshold") == THRESHOLD,
             "Versioned import audit identity/phase changed")
    _require(report.get("native_eligible_trajectory_count") == NATIVE_ELIGIBLE_TRAIN and
             report.get("dataset_train_member_count") == IMPORTED_TRAIN and
             report.get("missing_trajectory_count") == MISSING_FROM_IMPORT and
             report.get("extra_dataset_member_ids") == [] and
             report.get("operation_status") == "succeeded" and
             report.get("operation_added_count") == IMPORTED_TRAIN and
             report.get("operation_skipped_count") == 0 and
             report.get("operation_source_errors") == [],
             "Versioned import audit count/operation changed")
    _require(len(rows) == MISSING_FROM_IMPORT and len(set(ids)) == MISSING_FROM_IMPORT and
             len(tasks) == report.get("missing_distinct_task_ids") == 3 and
             report.get("missing_by_task_id") ==
             {task: sum(row.get("task_id") == task for row in rows) for task in tasks} and
             all(row.get("policy_step") == 204 and row.get("reward") == THRESHOLD and
                 row.get("termination_reason") == "ENV_DONE" and
                 row.get("num_steps") == 1 for row in rows) and
             report.get("step_204_native_positive_count") == 51 and
             report.get("step_204_imported_positive_count") == 40 and
             report.get("completed_optimizer_steps") == 204,
             "Versioned import audit does not explain the 11 exact exclusions")
    return report, hashlib.sha256(raw).hexdigest()


def request() -> dict:
    _, audit_sha256, heldout_count = read_audit()
    _, import_audit_sha256 = read_import_audit()
    return {
        "agent_id": AGENT_ID, "model": MODEL, "dataset_name": DATASET_NAME,
        "train_run_id": V4_RUN, "train_filter": {"type": "reward_threshold", "value": THRESHOLD},
        "train_count": IMPORTED_TRAIN,
        "native_eligible_train_count": NATIVE_ELIGIBLE_TRAIN,
        "missing_native_eligible_count": MISSING_FROM_IMPORT,
        "heldout_eval_id": HELDOUT_EVAL,
        "heldout_count": heldout_count, "parent_checkpoint_id": PARENT_CHECKPOINT,
        "baseline_options": BASELINE_OPTIONS, "pilot_options": PILOT_OPTIONS,
        "cost_basis": {
            "recorded_baseline_run_id": BASELINE_RUN_ID,
            "recorded_baseline_tokens_per_batch": RECORDED_BASELINE_TOKENS_PER_BATCH,
            "recorded_baseline_batch_size": BASELINE_BATCH,
            "context_tokens_per_example": CONTEXT_TOKENS_PER_EXAMPLE,
            "train_usd_per_m_tokens": TRAIN_USD_PER_M_TOKENS,
        },
        "audit_sha256": audit_sha256,
        "import_audit_sha256": import_audit_sha256,
    }


def request_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


@contextmanager
def locked_state():
    lock_path = STATE.with_name(STATE.name + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load_state(plan: dict) -> dict:
    fingerprint = request_hash(plan)
    if STATE.exists():
        state = json.loads(STATE.read_text())
        _require(state.get("plan_hash") == fingerprint and
                 state.get("request") == plan,
                 "Saved pilot state belongs to a different audit/plan")
        return state
    return {"plan_hash": fingerprint, "request": plan,
            "dataset_id": None, "add_operations": {},
            "baseline_run_id": None, "pilot_run_id": None}


def migrate_audit(client: Client, plan: dict) -> None:
    """Audited, read-only cloud verification before a local state migration."""
    _require(STATE.exists(), "No saved dataset state exists to migrate")
    state = json.loads(STATE.read_text())
    old = state.get("request", {})
    _require(state.get("plan_hash") == LEGACY_PLAN_HASH and
             request_hash(old) == LEGACY_PLAN_HASH and
             old.get("audit_sha256") == LEGACY_AUDIT_SHA256 and
             old.get("train_count") == NATIVE_ELIGIBLE_TRAIN and
             state.get("dataset_id") == EXISTING_DATASET and
             state.get("add_operations") == {"train": EXISTING_TRAIN_OPERATION} and
             state.get("baseline_run_id") is None and state.get("pilot_run_id") is None,
             "Legacy state is not the exact partially imported draft")
    expected_old = dict(plan)
    expected_old.pop("import_audit_sha256")
    expected_old.pop("native_eligible_train_count")
    expected_old.pop("missing_native_eligible_count")
    expected_old["audit_sha256"] = LEGACY_AUDIT_SHA256
    expected_old["train_count"] = NATIVE_ELIGIBLE_TRAIN
    _require(old == expected_old, "Legacy plan differs beyond documented audit/count updates")

    operation = client.datasets.operations.retrieve(EXISTING_TRAIN_OPERATION)
    _require(operation.dataset_id == EXISTING_DATASET and
             operation.status == "succeeded" and
             operation.added_count == IMPORTED_TRAIN and
             operation.skipped_count == 0 and not operation.source_errors,
             "Existing train add operation differs from versioned import audit")
    dataset = client.datasets.retrieve(EXISTING_DATASET)
    _require(dataset.dataset_id == EXISTING_DATASET and dataset.agent_id == AGENT_ID and
             dataset.name == DATASET_NAME and dataset.status == "draft" and
             dataset.train_count == IMPORTED_TRAIN and dataset.heldout_count == 0 and
             len(dataset.lineage) == 1,
             "Existing draft dataset identity/count changed before migration")
    import_report, import_sha = read_import_audit()
    omitted = {row["trajectory_id"] for row in import_report["missing_trajectory_rows"]}
    seen: set[str] = set()
    for member in client.datasets.members.list(EXISTING_DATASET, limit=100):
        _require(member.split == "train" and member.source_id == V4_RUN and
                 member.trajectory_id not in omitted and
                 member.trajectory_id not in seen and
                 math.isfinite(member.reward) and member.reward >= THRESHOLD,
                 "Existing draft has an unexpected, duplicate, or omitted member")
        seen.add(member.trajectory_id)
        _require(len(seen) <= IMPORTED_TRAIN, "Existing draft has too many members")
    _require(len(seen) == IMPORTED_TRAIN, "Existing draft member enumeration incomplete")

    state["request"] = plan
    state["plan_hash"] = request_hash(plan)
    state["audit_migration"] = {
        "version": "shot-sft-audit-state-migration-v1",
        "previous_plan_hash": LEGACY_PLAN_HASH,
        "previous_source_audit_sha256": LEGACY_AUDIT_SHA256,
        "current_source_audit_sha256": plan["audit_sha256"],
        "import_audit_sha256": import_sha,
        "dataset_id": EXISTING_DATASET,
        "train_add_operation_id": EXISTING_TRAIN_OPERATION,
        "native_eligible_count": NATIVE_ELIGIBLE_TRAIN,
        "dataset_member_count": IMPORTED_TRAIN,
        "missing_trajectory_ids": sorted(omitted),
        "cloud_mutation": False,
    }
    save_state(state)
    print("Migrated existing local state after read-only cloud verification:",
          EXISTING_DATASET, "members", IMPORTED_TRAIN,
          "native eligible", NATIVE_ELIGIBLE_TRAIN,
          "omitted", MISSING_FROM_IMPORT)


def verify_baseline_record(client: Client, run_id: str) -> object:
    _require(run_id == BASELINE_RUN_ID, "Baseline run ID differs from the audited cost basis")
    run = client.rl.runs.retrieve(run_id)
    options = run.options
    _require(run.training_run_id == BASELINE_RUN_ID and
             run.status in {"pending", "running", "succeeded"} and
             run.agent_id == AGENT_ID and run.base_model_slug == MODEL and
             run.parent_checkpoint_id == PARENT_CHECKPOINT and
             options.algorithm == "sft" and
             options.dataset_id == EXISTING_DATASET and
             options.num_steps == 0 and options.batch_size == BASELINE_BATCH and
             options.max_tokens_per_turn == MAX_TOKENS_PER_TURN and
             options.val_enabled is True and
             options.tokens_per_batch == RECORDED_BASELINE_TOKENS_PER_BATCH,
             "Submitted baseline identity or recorded SFT token allocation changed")
    return run


def migrate_pilot_budget(client: Client, plan: dict) -> None:
    """Verify finalized dataset and baseline; revise only local pilot plan/cost basis."""
    _require(STATE.exists(), "Saved SFT pilot state is missing")
    state = json.loads(STATE.read_text())
    old = state.get("request", {})
    _require(state.get("plan_hash") == PRE_BUDGET_PLAN_HASH and
             request_hash(old) == PRE_BUDGET_PLAN_HASH and
             state.get("dataset_id") == EXISTING_DATASET and
             state.get("add_operations") ==
             {"train": EXISTING_TRAIN_OPERATION, "heldout": HELDOUT_OPERATION} and
             state.get("baseline_run_id") == BASELINE_RUN_ID and
             state.get("pilot_run_id") is None and
             state.get("audit_migration", {}).get("version") ==
             "shot-sft-audit-state-migration-v1",
             "State is not the exact finalized-dataset/submitted-baseline plan")
    expected_old = dict(plan)
    expected_old.pop("cost_basis")
    expected_old["pilot_options"] = dict(PILOT_OPTIONS, batch_size=BASELINE_BATCH)
    _require(old == expected_old,
             "Saved request differs beyond the pilot batch/cost-basis correction")
    verify_dataset(client, EXISTING_DATASET, plan, finalized=True)
    verify_baseline_record(client, BASELINE_RUN_ID)
    estimate = projected_token_cost(plan["heldout_count"])
    _require(estimate["pilot_estimate_usd"] <= PILOT_ALLOWANCE_USD and
             estimate["baseline_heldout_estimate_usd"] <= BASELINE_ALLOWANCE_USD,
             "Corrected pilot/baseline estimates exceed phase allowances")

    state["request"] = plan
    state["plan_hash"] = request_hash(plan)
    state["pilot_budget_migration"] = {
        "version": "shot-sft-pilot-budget-migration-v1",
        "previous_plan_hash": PRE_BUDGET_PLAN_HASH,
        "new_plan_hash": state["plan_hash"],
        "dataset_id": EXISTING_DATASET,
        "baseline_run_id": BASELINE_RUN_ID,
        "recorded_baseline_tokens_per_batch": RECORDED_BASELINE_TOKENS_PER_BATCH,
        "recorded_baseline_batch_size": BASELINE_BATCH,
        "inferred_context_tokens_per_example": CONTEXT_TOKENS_PER_EXAMPLE,
        "old_pilot_batch_size": BASELINE_BATCH,
        "new_pilot_batch_size": PILOT_BATCH,
        "pilot_train_token_allocation": estimate["train_token_ceiling"],
        "pilot_estimate_usd": estimate["pilot_estimate_usd"],
        "cloud_mutation": False,
    }
    save_state(state)
    print("Migrated local pilot budget after read-only cloud verification:",
          "batch", PILOT_BATCH, "train tokens", estimate["train_token_ceiling"],
          "pilot estimate $", estimate["pilot_estimate_usd"])


def save_state(state: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def idempotency_key(state: dict, phase: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     "eight-ball-shot-sft-v4-pilot:" + state["plan_hash"] + ":" + phase))


def projected_token_cost(heldout_count: int) -> dict:
    _require(RECORDED_BASELINE_TOKENS_PER_BATCH ==
             CONTEXT_TOKENS_PER_EXAMPLE * BASELINE_BATCH,
             "Recorded baseline batch tokens are not divisible by its batch size")
    train_tokens = STEPS * PILOT_BATCH * CONTEXT_TOKENS_PER_EXAMPLE
    heldout_tokens = heldout_count * MAX_TOKENS_PER_TURN
    # A separate 0-step baseline, then pilot step-0 and step-20 passes.
    baseline_usd = heldout_tokens * TRAIN_USD_PER_M_TOKENS / 1e6
    pilot_train_usd = train_tokens * TRAIN_USD_PER_M_TOKENS / 1e6
    pilot_heldout_usd = 2 * baseline_usd
    pilot_total_usd = pilot_train_usd + pilot_heldout_usd
    return {
        "observed_baseline_tokens_per_batch": RECORDED_BASELINE_TOKENS_PER_BATCH,
        "observed_baseline_batch_size": BASELINE_BATCH,
        "inferred_context_tokens_per_example": CONTEXT_TOKENS_PER_EXAMPLE,
        "planned_pilot_tokens_per_batch": PILOT_BATCH * CONTEXT_TOKENS_PER_EXAMPLE,
        "train_token_ceiling": train_tokens,
        "heldout_tokens_per_pass_turn_cap_estimate": heldout_tokens,
        "planned_heldout_passes": 3,
        "baseline_heldout_estimate_usd": round(baseline_usd, 4),
        "pilot_train_allocation_usd": round(pilot_train_usd, 4),
        "pilot_heldout_estimate_usd": round(pilot_heldout_usd, 4),
        "pilot_estimate_usd": round(pilot_total_usd, 4),
        "all_phases_estimate_usd": round(baseline_usd + pilot_total_usd, 4),
        "baseline_allowance_usd": BASELINE_ALLOWANCE_USD,
        "pilot_allowance_usd": PILOT_ALLOWANCE_USD,
    }


def plan_output(plan: dict) -> None:
    print(json.dumps({
        "mode": "offline plan; no Trajectory API calls or cloud mutations",
        "request": plan,
        "cost": projected_token_cost(plan["heldout_count"]),
        "budget": {
            "user_reported_starting_credits_usd": STARTING_CREDITS_USD,
            "minimum_posted_cost_floor_usd": MIN_POSTED_USD,
            "unsettled_reserve_usd": UNSETTLED_RESERVE_USD,
            "future_evaluation_reserve_usd": FUTURE_EVAL_RESERVE_USD,
            "retained_margin_usd": RETAINED_MARGIN_USD,
            "baseline_allowance_usd": BASELINE_ALLOWANCE_USD,
            "pilot_allowance_usd": PILOT_ALLOWANCE_USD,
            "wallet_balance_verified": False,
        },
        "source_audit": str(AUDIT),
        "dataset_import_audit": str(IMPORT_AUDIT),
        "import_note": (
            "11,737 native v4 trajectories passed reward >=0.78, while the "
            "existing successful import added 11,726. The separate versioned "
            "audit names all 11 omitted clean trajectories. Its inferred cause "
            "is not a confirmed backend eligibility rule."
        ),
        "known_limits": (
            "v4 positives contain regular shots only, repeat some task states, "
            "and use a historical one-line jump/masse prompt; the 120-shot guarded "
            "replay sample has zero safety intents or side spin and low power. "
            "This is a supervised shot-style pilot, not evidence of stronger play."
        ),
        "post_pilot_gate": (
            "Do not promote from SFT loss. Independently compare the pilot checkpoint "
            "with step49 on paired guarded v9 heldout shots, including all 100 break "
            "states, foul/invalid-action counts, and regular/strategic rewards; then "
            "require a fresh paired full-game improvement gate before changing the "
            "playable bot. A regression or incomplete native coverage rejects it."
        ),
    }, indent=2, sort_keys=True))


def checked_client() -> Client:
    cli = ROOT / ".venv" / "bin" / "tj"
    identity = subprocess.run([str(cli), "--json", "--non-interactive", "whoami"],
                              capture_output=True, text=True, check=True, timeout=30)
    whoami = json.loads(identity.stdout)
    _require(whoami.get("authenticated") is True and
             whoami.get("organization_key") == ORG,
             "tj whoami did not confirm the pinned organization")
    client = Client()
    _require(str(client.base_url).rstrip("/") == "https://api.trajectory.ai" and
             whoami.get("base_url", "").rstrip("/") == "https://api.trajectory.ai",
             "SFT pilot is pinned to production Trajectory API")
    organization = client.organizations.retrieve_current()
    _require(organization.get("organization_key") == ORG,
             "Trajectory organization does not match pinned sf-hackathon")
    project = client.projects.retrieve(AGENT_ID)
    _require(project.agent_id == AGENT_ID and project.name == "eight-ball-shot-selection",
             "Trajectory project identity changed")
    return client


def validate_provenance(client: Client) -> None:
    source = client.rl.runs.retrieve(V4_RUN)
    _require(source.status == "cancelled" and source.agent_id == AGENT_ID and
             source.bench_id == V4_SPEC and source.base_model_slug == MODEL and
             source.options.algorithm == "gspo",
             "v4 source run identity/status changed")
    parent_run = client.rl.runs.retrieve(PARENT_RUN)
    _require(parent_run.agent_id == AGENT_ID and parent_run.base_model_slug == MODEL,
             "Parent training run identity changed")
    checkpoint = client.rl.checkpoints.retrieve(PARENT_RUN, PARENT_STEP)
    _require(checkpoint.checkpoint_id == PARENT_CHECKPOINT and
             checkpoint.training_run_id == PARENT_RUN and
             checkpoint.step_index == PARENT_STEP and
             checkpoint.base_model_slug == MODEL and checkpoint.is_deployable,
             "Playable step-49 parent checkpoint changed or is unavailable")
    heldout = client.evals.runs.retrieve(HELDOUT_EVAL)
    _require(heldout.status == "completed" and heldout.agent_id == AGENT_ID and
             heldout.bench_id == HELDOUT_SPEC and
             heldout.base_model_slug == MODEL and
             heldout.task_selection is not None and
             heldout.task_selection.split == "test" and
             heldout.total_rollouts == 1200 and
             heldout.parent_checkpoint_id == PARENT_CHECKPOINT,
             "Heldout v9 test evaluation identity/coverage changed")
    catalog = client.sft.list_options(base_model_slug=MODEL)
    choices = [entry for entry in catalog.models if entry.base_model_slug == MODEL]
    _require(len(choices) == 1, "Qwen3.6-35B-A3B is unavailable for SFT")
    metadata = choices[0].options
    for name, value in PILOT_OPTIONS.items():
        option = metadata.get(name)
        _require(option is not None and
                 (option.min is None or value >= option.min) and
                 (option.max is None or value <= option.max),
                 f"SFT option {name}={value} is outside live model bounds")


def posted_cost_usd(client: Client) -> float:
    first = client.billing.list_run_costs(offset=0, limit=50)
    _require(first.total >= len(first.items) and first.total > 0,
             "Billing returned no usable run costs")
    total_cents = 0.0
    seen: set[str] = set()
    for offset in range(0, first.total, 50):
        page = first if offset == 0 else client.billing.list_run_costs(offset=offset, limit=50)
        _require(page.snapshot_id == first.snapshot_id and page.total == first.total,
                 "Billing snapshot changed while paging; rerun cost gate")
        for item in page.items:
            _require(item.run_id not in seen and math.isfinite(item.cents) and item.cents >= 0,
                     "Billing contains duplicate or invalid run costs")
            seen.add(item.run_id)
            total_cents += item.cents
    _require(len(seen) == first.total, "Billing pagination omitted run costs")
    return total_cents / 100.0


def cost_gate(client: Client, phase: str, heldout_count: int,
              state: dict) -> None:
    estimate = projected_token_cost(heldout_count)
    _require(estimate["pilot_train_allocation_usd"] <= PILOT_ALLOWANCE_USD and
             estimate["pilot_estimate_usd"] <= PILOT_ALLOWANCE_USD and
             estimate["baseline_heldout_estimate_usd"] <= BASELINE_ALLOWANCE_USD and
             estimate["all_phases_estimate_usd"] <=
             BASELINE_ALLOWANCE_USD + PILOT_ALLOWANCE_USD,
             "Recorded-allocation SFT estimate exceeds phase allowances")
    if phase == "pilot":
        verify_baseline_record(client, state.get("baseline_run_id"))
    posted = posted_cost_usd(client)
    _require(posted >= MIN_POSTED_USD,
             "Posted billing is below the historical floor; possible missing charges")
    remaining_allowance = (PILOT_ALLOWANCE_USD if phase == "pilot" else
                           BASELINE_ALLOWANCE_USD + PILOT_ALLOWANCE_USD)
    reserves = UNSETTLED_RESERVE_USD + FUTURE_EVAL_RESERVE_USD + RETAINED_MARGIN_USD
    headroom = STARTING_CREDITS_USD - posted - reserves
    _require(headroom >= remaining_allowance,
             f"Cost gate failed: ${headroom:.2f} headroom < ${remaining_allowance:.2f} allowance")
    print(f"Cost gate: ${posted:.2f} posted, ${headroom:.2f} arithmetic headroom, "
          f"${remaining_allowance:.2f} remaining phase allowance. "
          "Credit wallet and unposted charges are not observable.")


def verify_dataset(client: Client, dataset_id: str, plan: dict,
                   *, finalized: bool) -> object:
    dataset = client.datasets.retrieve(dataset_id)
    _require(dataset.dataset_id == dataset_id and dataset.agent_id == AGENT_ID and
             dataset.name == DATASET_NAME and
             dataset.status == ("finalized" if finalized else "draft"),
             "Dataset identity or phase changed")
    _require(dataset.train_count == IMPORTED_TRAIN and
             dataset.heldout_count == plan["heldout_count"] and
             len(dataset.lineage) == 2,
             "Dataset counts/lineage differ from audited sources")
    count = 0
    for member in client.datasets.members.list(dataset_id, limit=100):
        expected_source = V4_RUN if member.split == "train" else HELDOUT_EVAL
        _require(member.source_id == expected_source and
                 math.isfinite(member.reward) and member.reward >= THRESHOLD and
                 member.trajectory_id and member.split in {"train", "heldout"},
                 "Dataset contains a wrong-source or low-reward member")
        count += 1
        _require(count <= IMPORTED_TRAIN + plan["heldout_count"],
                 "Dataset member page exceeded expected total")
    _require(count == IMPORTED_TRAIN + plan["heldout_count"],
             "Dataset member audit did not cover all trajectories")
    return dataset


def finish_add(client: Client, state: dict, phase: str, dataset_id: str,
               source_id: str, expected: int) -> None:
    existing = state["add_operations"].get(phase)
    if existing is None:
        kwargs = ({"training_run_ids": [source_id]} if phase == "train" else
                  {"eval_run_ids": [source_id]})
        operation = client.datasets.add_trajectories(
            dataset_id, filter={"type": "reward_threshold", "value": THRESHOLD},
            idempotency_key=idempotency_key(state, "add-" + phase), **kwargs)
        existing = operation.operation_id
        state["add_operations"][phase] = existing
        save_state(state)
    for _ in range(12):
        operation = client.datasets.operations.retrieve(existing)
        _require(operation.dataset_id == dataset_id and
                 operation.status != "failed" and not operation.source_errors,
                 f"Dataset {phase} add failed: {operation.error or operation.source_errors}")
        if operation.status == "succeeded":
            _require(operation.added_count + operation.skipped_count == expected,
                     f"Dataset {phase} add selected an unexpected count")
            return
        time.sleep(5)
    raise RuntimeError(f"Dataset {phase} add is {operation.status}; rerun dataset phase later")


def dataset_phase(client: Client, state: dict, plan: dict) -> None:
    dataset_id = state["dataset_id"]
    if dataset_id is None:
        dataset = client.datasets.create(name=DATASET_NAME, agent_id=AGENT_ID,
                                         idempotency_key=idempotency_key(state, "create"))
        _require(dataset.agent_id == AGENT_ID and dataset.name == DATASET_NAME and
                 dataset.status == "draft", "Created dataset differs from plan")
        dataset_id = dataset.dataset_id
        state["dataset_id"] = dataset_id
        save_state(state)
        print("Dataset draft:", dataset_id)
    dataset = client.datasets.retrieve(dataset_id)
    _require(dataset.agent_id == AGENT_ID and dataset.name == DATASET_NAME,
             "Saved dataset ID belongs to a different dataset")
    if dataset.status == "finalized":
        verify_dataset(client, dataset_id, plan, finalized=True)
        print("Dataset finalized:", dataset_id)
        return
    _require(dataset.status == "draft", "Dataset is neither draft nor finalized")
    finish_add(client, state, "train", dataset_id, V4_RUN, IMPORTED_TRAIN)
    finish_add(client, state, "heldout", dataset_id, HELDOUT_EVAL,
               plan["heldout_count"])
    verify_dataset(client, dataset_id, plan, finalized=False)
    finalized = client.datasets.finalize(dataset_id)
    _require(finalized.status == "finalized", "Dataset finalize did not complete")
    verify_dataset(client, dataset_id, plan, finalized=True)
    print("Dataset finalized:", dataset_id)


def complete_baseline_loss(client: Client, run_id: str, heldout_count: int) -> float:
    run = client.rl.runs.retrieve(run_id)
    _require(run.status == "succeeded" and run.agent_id == AGENT_ID and
             run.base_model_slug == MODEL and
             run.parent_checkpoint_id == PARENT_CHECKPOINT and
             run.options.algorithm == "sft" and
             run.options.num_steps == 0,
             "Zero-step SFT baseline is not successful from pinned parent")
    points = list(client.sft.losses.list_held_out_losses(run_id))
    initial = [point for point in points if point.step == 0]
    _require(len(initial) == 1 and
             initial[0].expected_samples == heldout_count and
             initial[0].completed_samples == heldout_count and
             initial[0].failed_samples == 0 and
             math.isfinite(initial[0].held_out_loss),
             "Zero-step heldout loss is missing or incomplete")
    return initial[0].held_out_loss


def baseline_phase(client: Client, state: dict, plan: dict, links: PlatformLinks) -> None:
    dataset_id = state.get("dataset_id")
    _require(isinstance(dataset_id, str), "Run dataset phase first")
    verify_dataset(client, dataset_id, plan, finalized=True)
    existing = state.get("baseline_run_id")
    if existing:
        loss = complete_baseline_loss(client, existing, plan["heldout_count"])
        print("Baseline complete:", existing, links.training(existing), "heldout loss", loss)
        return
    response = client.sft.train(
        base_model_slug=MODEL, dataset_id=dataset_id,
        parent_checkpoint_id=PARENT_CHECKPOINT, options=BASELINE_OPTIONS,
        display_name="8-ball v4 clean-shot SFT zero-step baseline",
        idempotency_key=idempotency_key(state, "baseline"))
    state["baseline_run_id"] = response.training_run_id
    save_state(state)
    print("Baseline submitted:", response.training_run_id,
          links.training(response.training_run_id))


def pilot_phase(client: Client, state: dict, plan: dict, links: PlatformLinks) -> None:
    dataset_id = state.get("dataset_id")
    baseline_id = state.get("baseline_run_id")
    _require(isinstance(dataset_id, str) and isinstance(baseline_id, str),
             "Finalized dataset and zero-step baseline are required")
    verify_dataset(client, dataset_id, plan, finalized=True)
    loss = complete_baseline_loss(client, baseline_id, plan["heldout_count"])
    print("Verified zero-step heldout loss:", loss)
    existing = state.get("pilot_run_id")
    if existing:
        run = client.rl.runs.retrieve(existing)
        _require(run.agent_id == AGENT_ID and run.base_model_slug == MODEL and
                 run.parent_checkpoint_id == PARENT_CHECKPOINT and
                 run.options.algorithm == "sft" and
                 run.options.num_steps == STEPS and
                 run.options.dataset_id == dataset_id,
                 "Saved pilot run identity changed")
        print("Pilot already submitted:", existing, links.training(existing), run.status)
        return
    response = client.sft.train(
        base_model_slug=MODEL, dataset_id=dataset_id,
        parent_checkpoint_id=PARENT_CHECKPOINT, options=PILOT_OPTIONS,
        display_name="8-ball v4 clean-shot SFT 20-step pilot",
        idempotency_key=idempotency_key(state, "pilot"))
    state["pilot_run_id"] = response.training_run_id
    save_state(state)
    print("Pilot submitted:", response.training_run_id,
          links.training(response.training_run_id))


def status_phase(client: Client, state: dict, plan: dict, links: PlatformLinks) -> None:
    dataset_id = state.get("dataset_id")
    if dataset_id:
        dataset = client.datasets.retrieve(dataset_id)
        print("Dataset:", dataset_id, dataset.status, dataset.train_count,
              dataset.heldout_count)
    for phase in ("baseline", "pilot"):
        run_id = state.get(phase + "_run_id")
        if run_id:
            run = client.rl.runs.retrieve(run_id)
            print(phase.title() + ":", run_id, run.status, links.training(run_id))
            if phase == "baseline" and run.status == "succeeded":
                print("Baseline heldout loss:",
                      complete_baseline_loss(client, run_id, plan["heldout_count"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="plan",
                        choices=("plan", "migrate-audit", "migrate-pilot-budget",
                                 "dataset", "baseline", "pilot", "status"))
    parser.add_argument("--execute", action="store_true",
                        help="Required for any cloud mutation")
    args = parser.parse_args()
    plan = request()
    if args.phase == "plan":
        _require(not args.execute, "--execute must name a mutation phase")
        plan_output(plan)
        return
    if args.phase == "migrate-audit":
        _require(not args.execute, "migrate-audit verifies cloud state but only edits local state")
        with locked_state():
            migrate_audit(checked_client(), plan)
        return
    if args.phase == "migrate-pilot-budget":
        _require(not args.execute,
                 "migrate-pilot-budget verifies cloud state but only edits local state")
        with locked_state():
            migrate_pilot_budget(checked_client(), plan)
        return
    if args.phase in {"dataset", "baseline", "pilot"}:
        _require(args.execute, f"{args.phase} can mutate Trajectory; pass --execute")
    else:
        _require(not args.execute, "status is read-only; omit --execute")
    with locked_state():
        state = load_state(plan)
        client = checked_client()
        links = PlatformLinks(ORG)
        if args.phase == "status":
            status_phase(client, state, plan, links)
            return
        validate_provenance(client)
        cost_gate(client, args.phase, plan["heldout_count"], state)
        save_state(state)
        if args.phase == "dataset":
            dataset_phase(client, state, plan)
        elif args.phase == "baseline":
            baseline_phase(client, state, plan, links)
        else:
            pilot_phase(client, state, plan, links)


if __name__ == "__main__":
    main()
