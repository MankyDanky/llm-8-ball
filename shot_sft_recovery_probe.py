"""One-step, cost-gated SFT recovery probe after the failed zero-step baseline.

``plan`` makes no network calls. ``preflight`` and ``status`` are read-only.
Only ``submit --execute`` can create a Trajectory run. A deterministic
idempotency key and an atomic local receipt make retries refer to the same run.
This script neither evaluates nor promotes its checkpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-shot-sft-recovery-probe-state.json"
PILOT_STATE = ROOT / ".trajectory-shot-sft-v4-pilot-state.json"
SOURCE_AUDIT = ROOT / "shot_sft_source_audit.json"
IMPORT_AUDIT = ROOT / "shot_sft_dataset_import_audit.json"

ORG = "sf-hackathon"
PROJECT = "agt_3cba480f6c9941af8108360e76ac4be5"
PROJECT_NAME = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
DATASET = "dset_a17f586721ce6fe0c995996f921fdd3b"
DATASET_NAME = "eight-ball-v4-clean-shot-sft-pilot-v1"
SOURCE_RUN = "trn_189a30e22e514d4585641b085ca1e786"
SOURCE_SPEC = "bm_c3a3af873c7342249af5543f97fc0d77"
HELDOUT_EVAL = "evr_510b48b98d3b45b98d959d870c7dd51a"
HELDOUT_SPEC = "bm_d49535d145e6476089df3d2bcb9ff03c"
TRAIN_ADD = "dso_ca839b53df1c43ab5676416d283e86bd"
HELDOUT_ADD = "dso_9bac40b47bb82ba36eaf8f697b224f33"
PARENT_RUN = "trn_6ccf4637e4cf4695a86fa98d10de3278"
PARENT_STEP = 49
PARENT_CHECKPOINT = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
FAILED_BASELINE = "trn_7a9c5206ed11476a8d15aaaffdaf4a54"
SOURCE_AUDIT_SHA = "c808770056cd5ea93af5ec4cedac47b8c9a4d32dbb6c3749b1a59695d7a77726"
IMPORT_AUDIT_SHA = "d8bbd52f81f6df7e03cf230bfdbaccca1fbe2b5b482f22a79db9791ded8ab8cb"
PILOT_PLAN_HASH = "0bef859c36ac1787e0c009333092451cd885f72e35e8d21a3ac3915e9918a595"

TRAIN_COUNT = 11_726
HELDOUT_COUNT = 621
CONTEXT_TOKENS_PER_EXAMPLE = 262_142  # Baseline recorded 4,194,272 / batch 16.
TRAIN_USD_PER_M_TOKENS = 2.0544     # Installed Trajectory Qwen training price.
PROBE_ALLOWANCE_USD = 5.0
STARTING_CREDITS_USD = 1_000.0      # User-reported; wallet balance is not verified.
MIN_POSTED_USD = 482.43              # Historical cost floor, not current spending.
UNSETTLED_RESERVE_USD = 75.0
FUTURE_EVAL_RESERVE_USD = 100.0
RETAINED_MARGIN_USD = 150.0

OPTIONS = {
    "num_steps": 1,
    "batch_size": 1,
    "max_tokens_per_turn": 4096,
    "val_enabled": False,
    "learning_rate": 5e-6,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request() -> dict:
    require(sha256_file(SOURCE_AUDIT) == SOURCE_AUDIT_SHA,
            "Frozen source audit changed")
    require(sha256_file(IMPORT_AUDIT) == IMPORT_AUDIT_SHA,
            "Frozen dataset import audit changed")
    pilot = json.loads(PILOT_STATE.read_text())
    require(pilot.get("plan_hash") == PILOT_PLAN_HASH and
            pilot.get("dataset_id") == DATASET and
            pilot.get("add_operations") == {"train": TRAIN_ADD, "heldout": HELDOUT_ADD} and
            pilot.get("baseline_run_id") == FAILED_BASELINE and
            pilot.get("pilot_run_id") is None,
            "Existing SFT pilot state differs from the audited failed-baseline state")
    source = json.loads(SOURCE_AUDIT.read_text())
    require(source["sources"]["v4"]["run_id"] == SOURCE_RUN and
            source["sources"]["v4"]["bench_id"] == SOURCE_SPEC and
            source["heldout_v9_step49_eval"]["eval_run_id"] == HELDOUT_EVAL and
            source["heldout_v9_step49_eval"]["bench_id"] == HELDOUT_SPEC and
            source["heldout_v9_step49_eval"]["threshold_eligible_members"] == HELDOUT_COUNT,
            "Source audit does not match pinned training and heldout provenance")
    imported = json.loads(IMPORT_AUDIT.read_text())
    require(imported["dataset_id"] == DATASET and
            imported["dataset_train_member_count"] == TRAIN_COUNT and
            imported["dataset_operation_id"] == TRAIN_ADD,
            "Import audit does not match pinned finalized dataset")
    return {
        "version": "shot-sft-recovery-probe-v1",
        "organization": ORG,
        "project_id": PROJECT,
        "model": MODEL,
        "dataset_id": DATASET,
        "parent_checkpoint_id": PARENT_CHECKPOINT,
        "failed_baseline_run_id": FAILED_BASELINE,
        "source_audit_sha256": SOURCE_AUDIT_SHA,
        "import_audit_sha256": IMPORT_AUDIT_SHA,
        "pilot_plan_hash": PILOT_PLAN_HASH,
        "options": OPTIONS,
    }


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def idempotency_key(value: dict) -> str:
    return str(uuid5(NAMESPACE_URL, "eight-ball-sft-recovery:" + fingerprint(value)))


def estimate() -> dict:
    allocated = CONTEXT_TOKENS_PER_EXAMPLE * OPTIONS["batch_size"] * OPTIONS["num_steps"]
    usd = allocated * TRAIN_USD_PER_M_TOKENS / 1_000_000
    require(usd < PROBE_ALLOWANCE_USD,
            "One-step context allocation exceeds the probe allowance")
    return {"allocated_train_tokens": allocated, "train_estimate_usd": round(usd, 4),
            "probe_allowance_usd": PROBE_ALLOWANCE_USD,
            "validation_enabled": False, "heldout_passes": 0}


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load_state(plan: dict) -> dict:
    expected = fingerprint(plan)
    if STATE.exists():
        value = json.loads(STATE.read_text())
        require(value.get("request_hash") == expected and value.get("request") == plan and
                value.get("idempotency_key") == idempotency_key(plan),
                "Saved probe receipt belongs to a different request")
        return value
    return {"request": plan, "request_hash": expected,
            "idempotency_key": idempotency_key(plan), "run_id": None}


def save_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def checked_client() -> Client:
    cli = ROOT / ".venv" / "bin" / "tj"
    identity = subprocess.run([str(cli), "--json", "--non-interactive", "whoami"],
                              capture_output=True, text=True, check=True, timeout=30)
    whoami = json.loads(identity.stdout)
    require(whoami.get("authenticated") is True and whoami.get("organization_key") == ORG and
            whoami.get("base_url", "").rstrip("/") == "https://api.trajectory.ai",
            "CLI is not authenticated to production sf-hackathon")
    client = Client()
    require(str(client.base_url).rstrip("/") == "https://api.trajectory.ai" and
            client.organizations.retrieve_current().get("organization_key") == ORG,
            "SDK client is not connected to production sf-hackathon")
    project = client.projects.retrieve(PROJECT)
    require(project.agent_id == PROJECT and project.name == PROJECT_NAME,
            "Trajectory project identity changed")
    return client


def verify_options(client: Client) -> None:
    catalog = client.sft.list_options(base_model_slug=MODEL)
    entries = [entry for entry in catalog.models if entry.base_model_slug == MODEL]
    require(len(entries) == 1, "The pinned Qwen model is unavailable for SFT")
    for name, value in OPTIONS.items():
        bound = entries[0].options.get(name)
        require(bound is not None and bound.type ==
                ("boolean" if isinstance(value, bool) else
                 "integer" if isinstance(value, int) else "number") and
                (bound.min is None or value >= bound.min) and
                (bound.max is None or value <= bound.max),
                f"SFT option {name}={value} is outside live bounds")


def verify_dataset_and_source(client: Client) -> None:
    source = client.rl.runs.retrieve(SOURCE_RUN)
    require(source.status == "cancelled" and source.agent_id == PROJECT and
            source.bench_id == SOURCE_SPEC and source.base_model_slug == MODEL,
            "Native training source changed")
    heldout = client.evals.runs.retrieve(HELDOUT_EVAL)
    require(heldout.status == "completed" and heldout.agent_id == PROJECT and
            heldout.bench_id == HELDOUT_SPEC and
            heldout.parent_checkpoint_id == PARENT_CHECKPOINT and
            heldout.total_rollouts == 1200,
            "Native heldout source changed")
    dataset = client.datasets.retrieve(DATASET)
    require(dataset.status == "finalized" and dataset.agent_id == PROJECT and
            dataset.name == DATASET_NAME and dataset.train_count == TRAIN_COUNT and
            dataset.heldout_count == HELDOUT_COUNT and len(dataset.lineage) == 2,
            "Finalized dataset identity or counts changed")
    expected = ((TRAIN_ADD, SOURCE_RUN, "training_run_ids", TRAIN_COUNT),
                (HELDOUT_ADD, HELDOUT_EVAL, "eval_run_ids", HELDOUT_COUNT))
    for row, (operation_id, source_id, source_key, count) in zip(dataset.lineage, expected):
        req = row.get("request", {})
        require(row.get("operation_id") == operation_id and
                row.get("status") == "succeeded" and row.get("added") == count and
                req.get(source_key) == [source_id] and
                req.get("filter") == {"type": "reward_threshold", "value": 0.78},
                "Finalized dataset lineage differs from audited clean-shot source")
    parent = client.rl.runs.retrieve(PARENT_RUN)
    require(parent.agent_id == PROJECT and parent.base_model_slug == MODEL,
            "Playable parent run changed")
    checkpoint = client.rl.checkpoints.retrieve(PARENT_RUN, PARENT_STEP)
    require(checkpoint.checkpoint_id == PARENT_CHECKPOINT and checkpoint.is_deployable and
            checkpoint.base_model_slug == MODEL and checkpoint.step_index == PARENT_STEP,
            "Playable step-49 parent checkpoint is unavailable")
    baseline = client.rl.runs.retrieve(FAILED_BASELINE)
    progress = client.rl.runs.progress(FAILED_BASELINE)
    options = baseline.options
    require(baseline.status == "failed" and baseline.agent_id == PROJECT and
            baseline.base_model_slug == MODEL and
            baseline.parent_checkpoint_id == PARENT_CHECKPOINT and
            options.algorithm == "sft" and options.dataset_id == DATASET and
            options.num_steps == 0 and options.batch_size == 16 and
            options.max_tokens_per_turn == 4096 and options.val_enabled is True and
            options.tokens_per_batch == 4_194_272 and
            progress.completed_steps == 0,
            "Failed zero-step baseline differs from the audited failure")


def posted_cost_usd(client: Client) -> float:
    first = client.billing.list_run_costs(offset=0, limit=50)
    require(first.total > 0 and first.total >= len(first.items),
            "Billing snapshot is empty or invalid")
    seen: set[str] = set()
    cents = 0.0
    for offset in range(0, first.total, 50):
        page = first if offset == 0 else client.billing.list_run_costs(offset=offset, limit=50)
        require(page.snapshot_id == first.snapshot_id and page.total == first.total,
                "Billing snapshot changed while paging")
        for item in page.items:
            require(item.run_id not in seen and math.isfinite(item.cents) and item.cents >= 0,
                    "Billing contains an invalid or duplicate cost")
            seen.add(item.run_id)
            cents += item.cents
    require(len(seen) == first.total, "Billing pagination omitted run costs")
    return cents / 100.0


def cost_gate(client: Client) -> dict:
    cost = estimate()
    posted = posted_cost_usd(client)
    require(posted >= MIN_POSTED_USD,
            "Posted billing fell below the historical floor")
    reserves = UNSETTLED_RESERVE_USD + FUTURE_EVAL_RESERVE_USD + RETAINED_MARGIN_USD
    headroom = STARTING_CREDITS_USD - posted - reserves
    require(headroom >= PROBE_ALLOWANCE_USD,
            f"Probe cost gate failed: ${headroom:.2f} headroom below $5 allowance")
    return {**cost, "posted_cost_usd": round(posted, 4),
            "arithmetic_headroom_after_reserves_usd": round(headroom, 4),
            "unsettled_reserve_usd": UNSETTLED_RESERVE_USD,
            "future_evaluation_reserve_usd": FUTURE_EVAL_RESERVE_USD,
            "retained_margin_usd": RETAINED_MARGIN_USD,
            "verified_wallet_balance": False}


def verify_run(client: Client, run_id: str) -> object:
    run = client.rl.runs.retrieve(run_id)
    options = run.options
    require(run.training_run_id == run_id and run.agent_id == PROJECT and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == PARENT_CHECKPOINT and
            options.algorithm == "sft" and options.dataset_id == DATASET and
            options.num_steps == 1 and options.batch_size == 1 and
            options.max_tokens_per_turn == 4096 and options.val_enabled is False and
            math.isclose(options.learning_rate, 5e-6, rel_tol=0, abs_tol=1e-12) and
            options.tokens_per_batch == CONTEXT_TOKENS_PER_EXAMPLE,
            "Submitted recovery run differs from pinned one-step request or allocation")
    return run


def probe_status(client: Client, run_id: str) -> dict:
    run = verify_run(client, run_id)
    progress = client.rl.runs.progress(run_id)
    require(progress.training_run_id == run_id and progress.status == run.status,
            "Training progress and run record disagree")
    metrics = list(client.sft.runs.list_step_metrics(run_id))
    checkpoints = list(client.rl.checkpoints.list(run_id))
    update = next((metric for metric in metrics if metric.step == 1), None)
    final = next((checkpoint for checkpoint in checkpoints
                  if checkpoint.step_index == 1), None)
    updated = bool(update is not None and math.isfinite(update.training_seconds) and
                   update.training_seconds > 0 and
                   update.training_loss is not None and
                   math.isfinite(update.training_loss) and
                   update.learning_rate is not None and
                   math.isfinite(update.learning_rate) and update.learning_rate > 0)
    deployable = bool(final is not None and final.training_run_id == run_id and
                      final.base_model_slug == MODEL and final.is_deployable and
                      final.checkpoint_id != PARENT_CHECKPOINT)
    passed = bool(run.status == "succeeded" and progress.completed_steps >= 1 and
                  updated and deployable)
    result = {
        "run_id": run_id, "status": run.status,
        "run_url": PlatformLinks(ORG).training(run_id),
        "completed_optimizer_steps": progress.completed_steps,
        "step_1_metric": update.model_dump(mode="json") if update else None,
        "step_1_checkpoint_id": final.checkpoint_id if final else None,
        "step_1_checkpoint_deployable": deployable,
        "optimizer_update_verified": updated,
        "recovery_probe_passed": passed,
        "promotion": "none; compare on heldout shots and paired full games before use",
    }
    if run.failure is not None:
        result["failure"] = run.failure.model_dump(mode="json")
    if run.status == "succeeded" and not passed:
        result["verification_error"] = (
            "Run reports success but lacks a committed step-1 SFT metric and/or "
            "a distinct deployable step-1 checkpoint")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="plan",
                        choices=("plan", "preflight", "submit", "status"))
    parser.add_argument("--execute", action="store_true",
                        help="Required only for submit, the sole cloud mutation")
    args = parser.parse_args()
    require(args.execute == (args.phase == "submit"),
            "Only submit --execute may create a cloud run")
    plan = request()
    if args.phase == "plan":
        print(json.dumps({"request": plan, "request_hash": fingerprint(plan),
                          "idempotency_key": idempotency_key(plan),
                          "cost": estimate(), "network_calls": False,
                          "cloud_mutation": False}, indent=2, sort_keys=True))
        return
    with locked_state():
        state = load_state(plan)
        client = checked_client()
        if args.phase == "status":
            run_id = state.get("run_id")
            print(json.dumps(probe_status(client, run_id) if run_id else
                             {"run_id": None, "status": "not submitted"},
                             indent=2, sort_keys=True))
            return
        verify_options(client)
        verify_dataset_and_source(client)
        cost = cost_gate(client)
        if args.phase == "preflight":
            print(json.dumps({"preflight": "passed", "request_hash": fingerprint(plan),
                              "dataset_id": DATASET, "parent_checkpoint_id": PARENT_CHECKPOINT,
                              "failed_baseline_run_id": FAILED_BASELINE,
                              "cost": cost, "cloud_mutation": False},
                             indent=2, sort_keys=True))
            return
        run_id = state.get("run_id")
        if run_id is None:
            # The key is deterministic. If submission succeeds but this process exits
            # before saving, a retry returns the same remote run.
            receipt = client.sft.train(
                base_model_slug=MODEL, dataset_id=DATASET,
                parent_checkpoint_id=PARENT_CHECKPOINT, options=OPTIONS,
                display_name="8-ball clean-shot one-step SFT recovery probe",
                idempotency_key=state["idempotency_key"])
            run_id = receipt.training_run_id
            state["run_id"] = run_id
            save_state(state)
        run = verify_run(client, run_id)
        print(json.dumps({"run_id": run_id, "status": run.status,
                          "run_url": PlatformLinks(ORG).training(run_id),
                          "cost_gate": cost,
                          "idempotent_receipt": str(STATE)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
