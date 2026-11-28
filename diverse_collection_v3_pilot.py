"""Explicit, budgeted v3 diagnostic, sample, and three-step pilot launcher.

``plan`` and ``budget`` are offline. All Trajectory writes are named commands.
This script never runs cloud work on import. The six diagnostics use base Qwen
only to check wiring; the sample evaluation is pinned to playable step-49.
Planning allowances are NOT provider-side dollar or rollout limits.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, RateLimitError
from trajectory.lib import DockerfileBuild, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.harness import game_from_state
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              checked_client, posted_costs, runtime_digest,
                              source_checkpoint)
from diverse_collection_v1.dataset import load_state
from diverse_collection_v3.harness import REWARD_NAME
from diverse_collection_v3.packaging import stage_runtime
from diverse_collection_v3.reward import grade_response
from diverse_collection_v3.spec import SPEC_NAME, build_spec, task_spec
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from prompt_v13 import observation


ROOT = Path(__file__).resolve().parent
# Keep the first uploaded spec's diagnostic receipts intact. Its reward could
# credit a first-shot foul after a weak continuation; this revision is distinct.
STATE = ROOT / ".trajectory-diverse-v3-foulguard-pilot-state.json"
REPORT = ROOT / "diverse_v3_foulguard_native_sample_report.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
DIAGNOSTICS = tuple((split, index) for split in ("train", "test")
                    for index in range(3))
TRAIN_STATES, TEST_STATES, SAMPLES_PER_STATE = 36, 12, 8
SAMPLE_ROLLOUTS = (TRAIN_STATES + TEST_STATES) * SAMPLES_PER_STATE
PILOT_STEPS, PILOT_ROLLOUT_ALLOWANCE = 3, 600
PILOT_VALIDATION_ALLOWANCE = 2 * 3
OPTIMIZER_ALLOWANCE = Decimal("10")

# Wallet balance is already net of *posted* charges. Subtracting the posted
# ledger again would double count. These are future/unsettled commitments only.
HOLDS = {
    "active_prompt_worst_case": Decimal("60"),
    "unsettled_sft": Decimal("89.0928"),
    "independent_game_evaluation": Decimal("100"),
    "margin": Decimal("150"),
    "superseded_v3_diagnostics_and_upload": Decimal("12"),
}
PHASE_CAPS = {"diagnostic": Decimal("9"),
              "upload": Decimal("3"),
              "sample": Decimal("2"),
              "pilot": Decimal("70")}
PHASES = tuple(PHASE_CAPS)
USER_REPORTED_ANCHOR = Decimal("542.04")
# These six posted bills are from the superseded reward's diagnostics. The
# model, prompts, input states, and one-response contract are identical to the
# corrected spec. They are a price reference only, never skill/reward evidence.
PRIOR_DIAGNOSTIC_EVAL_IDS = (
    "evr_b920f0c91eca4ffdbcfc206afe5a6e40",
    "evr_bc27eddf0bd84291ae3a27f1db20ff50",
    "evr_00b97504e20346deb662026536e3cc7e",
    "evr_83cd3727e25647d9a7f31e546c458714",
    "evr_20dd25f49558412d9b22477509028872",
    "evr_67fe632744954e0e81942bc6f08e7bf3",
)

EVAL_OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_num_tasks": TRAIN_STATES + TEST_STATES,
    "val_trajectories_per_task": SAMPLES_PER_STATE,
    "val_max_concurrent_trajectories": 8,
}
TRAIN_OPTIONS = {
    **{key: value for key, value in EVAL_OPTIONS.items()
       if not key.startswith("val_")},
    "algorithm": "gspo", "num_steps": PILOT_STEPS,
    "batch_size": 2, "group_size": 4,
    "max_concurrent_trajectories": 8,
    "learning_rate": 1e-5, "lr_warmup_steps": 1,
    "lr_hold_steps": PILOT_STEPS, "lr_min_ratio": .1,
    "val_interval_steps": PILOT_STEPS, "val_num_tasks": 3,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 3,
    "val_reasoning_effort": "off", "val_temperature": 1.0,
    "val_top_p": 1.0, "val_max_output_tokens_per_turn": 1024,
    "val_max_output_tokens_per_trajectory": 4096,
    "val_max_turns_per_trajectory": 4,
    "val_trajectory_timeout_seconds": 3600,
    "load_weights_only": True,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def amount(value: object) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Wallet amounts must be finite nonnegative numbers") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("Wallet amounts must be finite nonnegative numbers")
    return result


def wallet_quote(balance: object, phase: str) -> dict:
    """Reserve the current phase, all later phases, and only pending holds."""
    require(phase in PHASE_CAPS, "Unknown budget phase")
    wallet = amount(balance)
    commitments = sum(HOLDS.values(), Decimal(0))
    future = {name: cap for name, cap in PHASE_CAPS.items()
              if PHASES.index(name) >= PHASES.index(phase)}
    remaining = wallet - commitments - sum(future.values(), Decimal(0))
    return {
        "wallet_balance_credits": str(wallet),
        "pending_commitments_credits": {k: str(v) for k, v in HOLDS.items()},
        "phase_allowances_credits": {k: str(v) for k, v in future.items()},
        "uncommitted_after_all_holds_credits": str(remaining),
        "passes": remaining >= 0,
        "posted_ledger_subtracted_again": False,
        "conservative_full_holds_even_if_later_charges_settle": True,
        "hold_settlement_note": ("A fresh wallet already includes posted debits. "
                                 "These unchanged worst-case holds can count a later "
                                 "settled prompt/SFT charge twice and block work; "
                                 "they never increase spendable credit."),
        "provider_dollar_or_rollout_autostop": False,
    }


def fresh_wallet(balance: object, checked_at: str | None,
                 *, now: datetime | None = None) -> Decimal:
    require(checked_at is not None, "A fresh --wallet-checked-at is required")
    try:
        timestamp = datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Use ISO8601 UTC for --wallet-checked-at") from exc
    require(timestamp.tzinfo is not None, "Wallet timestamp needs a timezone")
    clock = now or datetime.now(timezone.utc)
    age = (clock - timestamp).total_seconds()
    require(-120 <= age <= 900,
            "Wallet balance must have been checked within 15 minutes")
    return amount(balance)


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    """Serialize receipt claims, including the unkeyed diagnostic API call."""
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v3-pilot-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def identity() -> dict:
    return {"spec_name": SPEC_NAME, "project_id": PROJECT_ID,
            "model": MODEL, "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest()}


def checked_state() -> dict:
    expected = identity()
    saved = read_state()
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved pilot state has a different {key}")
    return {**expected, **saved}


def request_key(operation: str, digest: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{SPEC_NAME}/{digest}/{SOURCE_CHECKPOINT_ID}/{operation}"))


def checked_project(client: Client) -> None:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    source_checkpoint(client, PROJECT_ID)


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple[str, int]], str]:
    spec = client.specs.retrieve(bench_id)
    expected = build_spec(train_count=TRAIN_STATES, test_count=TEST_STATES, repeats=1)
    require(spec.agent_id == PROJECT_ID and spec.name == expected.name and
            spec.description == expected.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Uploaded v3 spec is not the exact ready 48-state pilot")
    labels = {(item.split, item.name): item for item in expected.tasks}
    mapping: dict[str, tuple[str, int]] = {}
    seen: set[tuple[str, str]] = set()
    runtimes = set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        key = (item.split, item.label)
        local = labels.get(key)
        require(local is not None and key not in seen and item.task_id and
                item.task_id not in mapping and item.runtime_id and
                item.build_status == "ready" and
                item.run_command == local.run_command and
                {tag.label for tag in item.task_categories or []} == set(local.tags),
                f"Cloud v3 task differs: {item.label}")
        seen.add(key)
        runtimes.add(item.runtime_id)
        index = int(item.label.split("-repeat-")[0].rsplit("-", 1)[1])
        mapping[item.task_id] = (item.split, index)
    require(seen == set(labels) and len(runtimes) == 1,
            "Uploaded v3 spec has missing tasks or mixed runtimes")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and bool(runtime[0].content_hash),
            "Uploaded v3 runtime content hash is absent")
    return mapping, runtime[0].content_hash


def replay_native(item, detail, split: str, index: int) -> dict:
    """Independently replay one exact actor response through guarded Game.play."""
    state = load_state(index, split)
    require(item.termination_reason == "ENV_DONE" and item.reward is not None and
            detail.trajectory_id == item.trajectory_id and
            len(detail.steps or []) == 1 and not detail.steps[0].has_error,
            "Missing native ENV_DONE one-shot actor trajectory")
    messages = detail.steps[0].messages or []
    require(len(messages) == 3 and
            [message.role for message in messages] == ["system", "user", "assistant"] and
            messages[0].content == SYSTEM_PROMPT and
            messages[1].content == observation(game_from_state(state),
                                               state["shot_index"]) and
            isinstance(messages[2].content, str),
            "Native v3 prompt or actor reply differs from playable protocol")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing native v3 full-game reward component")
    grade = grade_response(messages[2].content, state)
    explanation = json.loads(components[0].explanation)
    expected = {"task_id": index, "split": split, "repeat_index": 0,
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"], **grade.summary()}
    # The native explanation is JSON: pocket-event tuples become arrays.
    expected = json.loads(json.dumps(expected))
    require(explanation == expected and
            math.isclose(float(item.reward), grade.reward, abs_tol=1e-6) and
            math.isclose(float(components[0].value), grade.reward, abs_tol=1e-6),
            "Native v3 reward differs from physical replay")
    action = (parse_shot(messages[2].content, state).payload
              if grade.schema_valid else None)
    return {"trajectory_id": item.trajectory_id, "split": split,
            "state_index": index, "state_sha256": state["state_sha256"],
            "scenario": state["scenario"], "reward": grade.reward,
            "winner": grade.winner, "schema_valid": grade.schema_valid,
            "first_shot_foul": grade.kind == "first_shot_foul",
            "tactical_kind": grade.tactical_kind,
            "tactical_metrics": grade.tactical_metrics,
            "action": action}


def signal_summary(rows: list[dict]) -> dict:
    expected = {(split, index) for split, count in
                (("train", TRAIN_STATES), ("test", TEST_STATES))
                for index in range(count)}
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["state_index"])].append(row)
    require(set(groups) == expected and
            all(len(group) == SAMPLES_PER_STATE for group in groups.values()),
            "Native sample screen lacks eight responses for every state")
    require(len({row["trajectory_id"] for row in rows}) == SAMPLE_ROLLOUTS,
            "Native sample screen has duplicate trajectories")
    require({row["state_sha256"] for row in rows if row["split"] == "train"}
            .isdisjoint({row["state_sha256"] for row in rows if row["split"] == "test"}),
            "Train and heldout tables overlap")
    valid = [row for row in rows if row["schema_valid"]]
    first_shot_fouls = [row for row in rows if row.get("first_shot_foul")]
    state_metrics = []
    for (split, index), group in sorted(groups.items()):
        legal = [row for row in group if row["schema_valid"]]
        clean = [row for row in legal if not row.get("first_shot_foul")]
        distinct = len({json.dumps(row["action"], sort_keys=True)
                        for row in legal})
        distinct_clean = len({json.dumps(row["action"], sort_keys=True)
                              for row in clean})
        spread = max((row["reward"] for row in clean), default=0) - \
                 min((row["reward"] for row in clean), default=0)
        winners = {row["winner"] for row in clean}
        actor = load_state(index, split)["turn"]
        state_metrics.append({"split": split, "state_index": index,
                              "scenario": group[0]["scenario"],
                              "valid": len(legal), "distinct_valid_actions": distinct,
                              "clean_shots": len(clean),
                              "distinct_clean_actions": distinct_clean,
                              "clean_hybrid_reward_spread": round(spread, 6),
                              "clean_terminal_winner_variation": actor in winners and
                              (1 - actor) in winners})
    training = [row for row in state_metrics if row["split"] == "train"]
    varied_by_scenario = Counter(row["scenario"] for row in training
                                 if row["distinct_clean_actions"] >= 2 and
                                 row["clean_hybrid_reward_spread"] >= .02)
    outcome_by_scenario = Counter(row["scenario"] for row in training
                                  if row["clean_terminal_winner_variation"])
    varied = sum(varied_by_scenario.values())
    outcome_varied = sum(outcome_by_scenario.values())
    safety = {split: {row["state_sha256"] for row in valid
                      if row["split"] == split and row["scenario"] == "safety" and
                      row["tactical_kind"] == "clean_defense" and
                      row["tactical_metrics"].get("positive_drop", 0) > .02}
              for split in ("train", "test")}
    declared_safety = {split: {row["state_sha256"] for row in valid
                               if row["split"] == split and
                               row["scenario"] == "safety" and
                               row["action"]["intent"] == "safety"}
                       for split in ("train", "test")}
    spin = {split: {row["state_sha256"] for row in valid
                    if row["split"] == split and row["scenario"] == "position" and
                    row["tactical_kind"] == "retained_called_pot" and
                    row["action"].get("side_spin", 0) != 0 and
                    row["tactical_metrics"].get("positive_spin_gain", 0) > .02}
            for split in ("train", "test")}
    gates = {
        "all_384_native_env_done": len(rows) == SAMPLE_ROLLOUTS,
        "at_least_95_percent_schema_valid": len(valid) / SAMPLE_ROLLOUTS >= .95,
        "at_least_25_percent_train_states_clean_hybrid_varied": varied >= 9,
        "at_least_25_percent_train_states_clean_terminal_outcome_varied": outcome_varied >= 9,
        "at_least_three_clean_hybrid_varied_per_scenario": all(
            varied_by_scenario[scenario] >= 3 for scenario in
            ("break", "safety", "position")),
        "at_least_three_clean_outcome_varied_per_scenario": all(
            outcome_by_scenario[scenario] >= 3 for scenario in
            ("break", "safety", "position")),
        "physical_clean_defense_in_two_train_one_test_state":
            len(safety["train"]) >= 2 and len(safety["test"]) >= 1,
        "useful_side_spin_in_two_train_one_test_state":
            len(spin["train"]) >= 2 and len(spin["test"]) >= 1,
    }
    return {"native_rollouts": len(rows), "schema_valid": len(valid),
            "first_shot_fouls": len(first_shot_fouls),
            "first_shot_fouls_by_scenario": dict(Counter(
                row["scenario"] for row in first_shot_fouls)),
            "train_states_with_material_hybrid_variation": varied,
            "train_states_with_terminal_outcome_variation": outcome_varied,
            "hybrid_varied_by_scenario": dict(varied_by_scenario),
            "outcome_varied_by_scenario": dict(outcome_by_scenario),
            "distinct_clean_safety_states":
            {split: len(states) for split, states in safety.items()},
            "distinct_declared_safety_states":
            {split: len(states) for split, states in declared_safety.items()},
            "distinct_useful_side_spin_states":
            {split: len(states) for split, states in spin.items()},
            "per_state": state_metrics, "gates": gates,
            "passes": all(gates.values())}


def sample_report(client: Client, bench_id: str, eval_id: str) -> dict:
    mapping, cloud_hash = verify_spec(client, bench_id)
    run = client.evals.runs.retrieve(eval_id)
    selection = run.task_selection
    require(run.status == "completed" and run.agent_id == PROJECT_ID and
            run.bench_id == bench_id and run.base_model_slug == MODEL and
            run.parent_checkpoint_id == SOURCE_CHECKPOINT_ID and
            run.total_rollouts == SAMPLE_ROLLOUTS and selection is not None and
            selection.split == "all" and
            selection.selected_task_count == TRAIN_STATES + TEST_STATES and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in EVAL_OPTIONS.items()),
            "Sample eval differs from pinned step-49, temp-1, 48×8 protocol")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    require(progress.total_rollouts == SAMPLE_ROLLOUTS and
            progress.terminal_rollouts == SAMPLE_ROLLOUTS and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == SAMPLE_ROLLOUTS and
            all(getattr(live, key, None) == 0 for key in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts")),
            "Sample eval has missing, failed, or unfinished attempts")
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id, limit=100))
    items = list(client.trajectories.list(eval_run_id=eval_id, limit=100))
    reward_by_id = {item.trajectory_id: item for item in rewards}
    require(len(rewards) == len(items) == SAMPLE_ROLLOUTS and
            len(reward_by_id) == SAMPLE_ROLLOUTS and
            {x.trajectory_id for x in rewards} ==
            {x.trajectory_id for x in items} and
            Counter(x.task_id for x in items) ==
            {task_id: SAMPLES_PER_STATE for task_id in mapping},
            "Sample eval lacks exactly eight unique trajectories per task")
    def audit_item(item) -> dict:
        require(item.status == "completed" and item.termination_reason == "ENV_DONE",
                "Sample eval includes non-native ending")
        split, index = mapping[item.task_id]
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = replay_native(item, detail, split, index)
        native_reward = reward_by_id[item.trajectory_id]
        require(native_reward.task_id == item.task_id and
                math.isclose(float(native_reward.reward), row["reward"], abs_tol=1e-6),
                "Eval reward record differs from native physical replay")
        return row

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(audit_item, items))
    require(run.reward_mean is not None and
            math.isclose(float(run.reward_mean),
                         math.fsum(row["reward"] for row in rows) / SAMPLE_ROLLOUTS,
                         abs_tol=1e-5),
            "Eval run mean differs from native physical replay")
    summary = signal_summary(rows)
    return {"version": "diverse-v3-native-sample-v1", "bench_id": bench_id,
            "eval_id": eval_id, "cloud_runtime_content_hash": cloud_hash,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest(), "summary": summary,
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def diagnostic_audit(client: Client, diagnostic_id: str,
                     split: str, index: int) -> dict:
    require(client.diagnostics.get_status(diagnostic_id).status == "completed",
            "Diagnostic is not completed")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    require(report.benchmark_diagnostic_id == diagnostic_id and
            report.status == "completed" and report.eval_run_id and
            not report.failure and report.base_model_slug == MODEL and
            len(report.tasks or []) == 1,
            "Diagnostic did not finish one base-Qwen task")
    item = report.tasks[0]
    require(item.status == "completed" and item.termination_reason == "ENV_DONE" and
            item.trajectory_id and item.reward is not None and not item.failure,
            "Diagnostic lacks native ENV_DONE grade")
    detail = client.trajectories.retrieve(item.trajectory_id,
                                          include_steps=True,
                                          include_reward_components=True)
    return {**replay_native(item, detail, split, index),
            "diagnostic_id": diagnostic_id, "eval_run_id": report.eval_run_id}


def audit_all_diagnostics(client: Client, saved: dict) -> dict:
    records = saved.get("diagnostics", {})
    require(set(records) == {str(i) for i in range(len(DIAGNOSTICS))},
            "All six diagnostic receipts are required")
    rows = []
    for i, (split, index) in enumerate(DIAGNOSTICS):
        diagnostic_id = records[str(i)].get("id")
        require(bool(diagnostic_id), f"Diagnostic {i} has no receipt")
        rows.append(diagnostic_audit(client, diagnostic_id, split, index))
    require(len({row["eval_run_id"] for row in rows}) == len(DIAGNOSTICS),
            "Six diagnostics do not have six distinct evaluation bills")
    return {"six_native_wiring_checks": True, "rows": rows,
            "model_skill_screen": False}


def diagnostic_pricing(rows: list[dict], by_run: dict[str, object]) -> dict:
    """Price 48×8 shots from six *posted* native diagnostic eval bills.

    Wallet movement can include unrelated runs, spec builds, or delayed
    charges. It is never used to estimate one-shot cost.
    """
    require(len(rows) == len(DIAGNOSTICS) and
            {(row["split"], row["state_index"]) for row in rows} ==
            set(DIAGNOSTICS), "Expected exact train/test × scenario diagnostics")
    ids = [row["eval_run_id"] for row in rows]
    require(len(set(ids)) == len(DIAGNOSTICS),
            "Diagnostic eval-run IDs are missing or repeated")
    missing = [run_id for run_id in ids if run_id not in by_run]
    require(not missing, f"Diagnostic eval bills have not posted: {missing}")
    billed = {run_id: amount(by_run[run_id]) for run_id in ids}
    require(all(value > 0 for value in billed.values()),
            "All six diagnostic eval bills must be positive")
    # Every scenario has 12 train and four test states. Eight samples per
    # state make 96 train and 32 test model calls per scenario.
    weighted = sum((Decimal(96 if row["split"] == "train" else 32) *
                    billed[row["eval_run_id"]] for row in rows), Decimal(0))
    projected = Decimal(2) * weighted
    return {"eval_run_ids": ids,
            "posted_diagnostic_bills_credits":
            {run_id: str(billed[run_id]) for run_id in ids},
            "posted_diagnostic_total_credits": str(sum(billed.values(), Decimal(0))),
            "largest_diagnostic_bill_credits": str(max(billed.values())),
            "weighted_384_shot_reference_credits": str(weighted),
            "projected_384_shot_credits_2x": str(projected),
            "sample_cap_credits": str(PHASE_CAPS["sample"]),
            "passes_sample_cap": projected <= PHASE_CAPS["sample"]}


def sample_pricing(rows: list[dict], by_run: dict[str, object]) -> dict:
    """Cap the finite screen using current bills or a 4x prior price reference.

    Only the sample may use the old bills while the corrected diagnostic bills
    await posting. Training still needs corrected bills, a posted sample bill,
    and a fresh wallet quote.
    """
    require(len(rows) == len(DIAGNOSTICS) and
            {(row["split"], row["state_index"]) for row in rows} ==
            set(DIAGNOSTICS), "Expected exact corrected-spec diagnostics")
    current_ids = [row["eval_run_id"] for row in rows]
    require(len(set(current_ids)) == len(DIAGNOSTICS),
            "Corrected diagnostic eval-run IDs are missing or repeated")
    if all(run_id in by_run for run_id in current_ids):
        pricing = diagnostic_pricing(rows, by_run)
        source, multiplier = "corrected_spec_posted_diagnostics", Decimal(2)
    else:
        prior_rows = []
        price_bills = dict(by_run)
        for (split, index), prior_id in zip(DIAGNOSTICS,
                                           PRIOR_DIAGNOSTIC_EVAL_IDS, strict=True):
            current_id = next(row["eval_run_id"] for row in rows
                              if (row["split"], row["state_index"]) ==
                              (split, index))
            require(prior_id in by_run,
                    f"Prior diagnostic eval bill has not posted: {prior_id}")
            prior_bill = amount(by_run[prior_id])
            current_bill = amount(by_run[current_id]) if current_id in by_run else Decimal(0)
            price_bills[prior_id] = max(prior_bill, current_bill)
            prior_rows.append({"split": split, "state_index": index,
                               "eval_run_id": prior_id})
        pricing = diagnostic_pricing(prior_rows, price_bills)
        source, multiplier = "max_prior_and_posted_corrected_diagnostics_price_only", Decimal(4)
    approved = multiplier * amount(pricing["weighted_384_shot_reference_credits"])
    return {**pricing,
            "price_reference_source": source,
            "price_reference_multiplier": str(multiplier),
            "current_diagnostic_bills_pending":
            [run_id for run_id in current_ids if run_id not in by_run],
            "approved_projection_credits": str(approved),
            "passes_sample_cap": approved <= PHASE_CAPS["sample"]}


def pilot_projection(diag_pricing: dict, sample_bill: object) -> dict:
    bill = amount(sample_bill)
    require(bill > 0 and diag_pricing.get("passes_sample_cap") is True,
            "Posted six-diagnostic pricing and posted sample bill are required")
    unit = max(amount(diag_pricing["largest_diagnostic_bill_credits"]),
               bill / SAMPLE_ROLLOUTS)
    estimate = Decimal("1.5") * unit * \
        (PILOT_ROLLOUT_ALLOWANCE + PILOT_VALIDATION_ALLOWANCE) + OPTIMIZER_ALLOWANCE
    return {"conservative_unit_credits": str(unit),
            "pilot_rollout_allowance": PILOT_ROLLOUT_ALLOWANCE,
            "validation_rollout_allowance": PILOT_VALIDATION_ALLOWANCE,
            "estimated_pilot_credits": str(estimate),
            "cap_credits": str(PHASE_CAPS["pilot"]),
            "passes": estimate <= PHASE_CAPS["pilot"],
            "provider_dollar_or_rollout_autostop": False}


def budget_gate(balance: object, checked_at: str | None, phase: str,
                *, user_anchor: bool = False) -> tuple[Decimal, dict]:
    if user_anchor:
        require(phase in {"diagnostic", "upload", "sample"},
                "User-reported anchor is limited to diagnostics, spec upload, "
                "and the capped sample evaluation")
        require(checked_at is None,
                "Do not attach an invented fresh timestamp to the wallet anchor")
        wallet = amount(balance)
        require(wallet == USER_REPORTED_ANCHOR,
                "Wallet anchor must match the user's 542.04-credit report")
    else:
        wallet = fresh_wallet(balance, checked_at)
    quote = wallet_quote(wallet, phase)
    if user_anchor:
        # The 542.04 report predates every revised-spec phase. Later phases
        # must keep earlier phase allowances reserved until a fresh balance
        # nets their actual debits, even if the SDK has not posted those bills.
        earlier = {name: cap for name, cap in PHASE_CAPS.items()
                   if PHASES.index(name) < PHASES.index(phase)}
        quote["prior_phase_allowances_since_anchor_credits"] = {
            name: str(cap) for name, cap in earlier.items()}
        remaining = (amount(quote["uncommitted_after_all_holds_credits"]) -
                     sum(earlier.values(), Decimal(0)))
        quote["uncommitted_after_all_holds_credits"] = str(remaining)
        quote["passes"] = remaining >= 0
    quote["wallet_source"] = ("user-reported 2026-11-26 anchor; not a current "
                              "balance" if user_anchor else
                              "fresh provider UI check")
    require(quote["passes"], f"Wallet does not cover all held allowances: {quote}")
    return wallet, quote


def stage_budget(args, phase: str) -> tuple[Decimal, dict]:
    return budget_gate(args.wallet_balance, args.wallet_checked_at, phase,
                       user_anchor=args.wallet_anchor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "diagnose",
                                             "diagnostics-report", "submit-samples",
                                             "samples-report", "submit-pilot",
                                             "watchdog"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at", help="Fresh provider UI timestamp, ISO8601 UTC")
    parser.add_argument("--wallet-anchor", action="store_true",
                        help="Use the 542.04 report for diagnostics/upload/capped samples only")
    parser.add_argument("--phase", choices=PHASES, default="diagnostic")
    parser.add_argument("--case", type=int, choices=range(len(DIAGNOSTICS)))
    parser.add_argument("--bench-id")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--cancel-on-limit", action="store_true",
                        help="Explicit watchdog cancellation of this pilot on breach")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"identity": identity(), "diagnostics": DIAGNOSTICS,
                          "sample_tasks": TRAIN_STATES + TEST_STATES,
                          "sample_rollouts": SAMPLE_ROLLOUTS,
                          "sample_options": EVAL_OPTIONS,
                          "pilot_options": TRAIN_OPTIONS,
                          "wallet_example_as_of_2026_11_26":
                          wallet_quote("542.04", "diagnostic"),
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "budget":
        require(args.wallet_balance is not None, "--wallet-balance is required")
        print(json.dumps(wallet_quote(args.wallet_balance, args.phase), indent=2))
        return
    saved = checked_state()
    client = checked_client()
    checked_project(client)
    links = PlatformLinks(ORG)
    if args.command == "diagnose":
        require(args.case is not None, "diagnose requires --case")
        wallet, quote = stage_budget(args, "diagnostic")
        split, index = DIAGNOSTICS[args.case]
        with locked_state():
            saved = checked_state()
            records = saved.setdefault("diagnostics", {})
            record = records.setdefault(str(args.case), {})
            if record.get("id"):
                print(json.dumps({"diagnostic_id": record["id"], "existing": True}, indent=2))
                return
            require(not record.get("submitted"),
                    "Diagnostic receipt is ambiguous; inspect provider before retrying")
            if "wallet_before_diagnostics" not in saved:
                saved["wallet_before_diagnostics"] = str(wallet)
            spent = amount(saved["wallet_before_diagnostics"]) - wallet
            require(0 <= spent <= PHASE_CAPS["diagnostic"],
                    "Diagnostic wallet allowance was exhausted or credits changed")
            record["submitted"] = True  # SDK diagnostic has no idempotency key.
            write_state(saved)
        with tempfile.TemporaryDirectory(prefix="pool-v3-diagnostic-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before diagnostic submission")
            task = task_spec(index, split).model_copy(
                update={"runtime": DockerfileBuild("Dockerfile")})
            try:
                receipt = start_task_diagnostic(
                    client, task, agent_id=PROJECT_ID, root=root,
                    base_model_slug=MODEL,
                    options={key: value for key, value in EVAL_OPTIONS.items()
                             if not key.startswith("val_")})
            except RateLimitError as exc:
                if "concurrency_limit_exceeded" not in str(exc):
                    raise
                # This exact provider response confirms that no diagnostic was
                # created. Keep the marker for every ambiguous failure.
                with locked_state():
                    saved = checked_state()
                    record = saved["diagnostics"][str(args.case)]
                    require(not record.get("id"), "Diagnostic receipt changed")
                    record["submitted"] = False
                    record["last_error"] = "concurrency_limit_exceeded"
                    write_state(saved)
                raise RuntimeError("Diagnostic rejected by org concurrency limit; "
                                   "safe to retry when a slot opens") from exc
        with locked_state():
            saved = checked_state()
            record = saved["diagnostics"][str(args.case)]
            require(record.get("submitted") and not record.get("id"),
                    "Diagnostic claim changed during submission")
            record["id"] = receipt.benchmark_diagnostic_id
            record.pop("last_error", None)
            write_state(saved)
        print(json.dumps({"diagnostic_id": receipt.benchmark_diagnostic_id,
                          "case": args.case,
                          "wallet_gate": quote}, indent=2))
        return
    if args.command == "diagnostics-report":
        report = audit_all_diagnostics(client, saved)
        _, by_run = posted_costs(client)
        ids = [row["eval_run_id"] for row in report["rows"]]
        missing = [run_id for run_id in ids if run_id not in by_run]
        report["missing_posted_eval_bills"] = missing
        report["pricing_ready"] = not missing
        if not missing:
            report["pricing"] = diagnostic_pricing(report["rows"], by_run)
        if args.wallet_balance is not None:
            wallet = fresh_wallet(args.wallet_balance, args.wallet_checked_at)
            report["wallet_gate"] = wallet_quote(wallet, "sample")
        print(json.dumps(report, indent=2))
        return
    if args.command == "submit-samples":
        wallet, quote = stage_budget(args, "sample")
        diagnostics = audit_all_diagnostics(client, saved)
        require(args.bench_id is not None, "submit-samples needs --bench-id")
        require(saved.get("bench_id") in (None, args.bench_id),
                "Sample spec differs from uploaded pilot spec")
        mapping, cloud_hash = verify_spec(client, args.bench_id)
        require(len(mapping) == TRAIN_STATES + TEST_STATES,
                "Wrong sample task count")
        require(saved.get("cloud_runtime_content_hash", cloud_hash) == cloud_hash,
                "Cloud runtime content changed")
        _, by_run = posted_costs(client)
        pricing = sample_pricing(diagnostics["rows"], by_run)
        require(pricing["passes_sample_cap"],
                f"Conservative posted diagnostic price projects over sample cap: {pricing}")
        if saved.get("eval_id"):
            print(json.dumps({"eval_id": saved["eval_id"], "existing": True}, indent=2))
            return
        receipt = client.evals.create(
            bench_id=args.bench_id, base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            task_split="all", options=EVAL_OPTIONS,
            display_name="V3 step49 native game-outcome signal, 48x8 shots",
            idempotency_key=request_key(f"sample/{args.bench_id}",
                                        saved["runtime_sha256"]))
        saved.update(bench_id=args.bench_id, eval_id=receipt.eval_run_id,
                     cloud_runtime_content_hash=cloud_hash,
                     diagnostic_pricing=pricing,
                     sample_projection_credits=pricing["approved_projection_credits"])
        write_state(saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": links.evaluation(saved["eval_id"]),
                          "projected_credits": pricing["approved_projection_credits"],
                          "price_reference_source": pricing["price_reference_source"],
                          "wallet_gate": quote}, indent=2))
        return
    if args.command == "samples-report":
        require(saved.get("bench_id") and saved.get("eval_id"),
                "No submitted native sample screen")
        require(not args.output.exists(), "Refusing to overwrite native sample report")
        report = sample_report(client, saved["bench_id"], saved["eval_id"])
        require(report["cloud_runtime_content_hash"] ==
                saved.get("cloud_runtime_content_hash") and
                report["runtime_sha256"] == saved["runtime_sha256"],
                "Sample report runtime differs from submitted runtime")
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        saved["sample_report_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
        write_state(saved)
        print(json.dumps({"report": str(args.output.resolve()),
                          "summary": report["summary"],
                          "url": links.evaluation(saved["eval_id"])}, indent=2))
        return
    if args.command == "submit-pilot":
        wallet, quote = stage_budget(args, "pilot")
        require(saved.get("bench_id") and saved.get("eval_id") and
                args.output.is_file() and saved.get("sample_report_sha256") ==
                hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "Pinned native sample report is required")
        local = json.loads(args.output.read_text())
        require(local["summary"]["passes"],
                "Native step-49 outcome, safety, and spin signal did not pass")
        fresh = sample_report(client, saved["bench_id"], saved["eval_id"])
        require(fresh == local and fresh["summary"]["passes"],
                "Fresh native physical replay does not match pinned signal report")
        diagnostics = audit_all_diagnostics(client, saved)
        _, by_run = posted_costs(client)
        pricing = diagnostic_pricing(diagnostics["rows"], by_run)
        sample_bill = by_run.get(saved["eval_id"], 0)
        projection = pilot_projection(pricing, sample_bill)
        require(projection["passes"], f"Pilot measured cost gate failed: {projection}")
        if saved.get("pilot_id"):
            print(json.dumps({"pilot_id": saved["pilot_id"], "existing": True}, indent=2))
            return
        receipt = client.rl.train(
            bench_id=saved["bench_id"], base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            options=TRAIN_OPTIONS,
            display_name="V3 Qwen three-step guarded hybrid signal pilot",
            idempotency_key=request_key(f"pilot/{saved['bench_id']}/{saved['eval_id']}",
                                        saved["runtime_sha256"]))
        saved["pilot_id"] = receipt.training_run_id
        saved["pilot_wallet_at_submit"] = str(wallet)
        saved["pilot_cost_projection"] = projection
        write_state(saved)
        print(json.dumps({"pilot_id": saved["pilot_id"],
                          "url": links.training(saved["pilot_id"]),
                          "projection": projection, "wallet_gate": quote,
                          "warning": "No provider-side dollar or rollout stop; watchdog must run while active."},
                         indent=2))
        return
    if args.command == "watchdog":
        pilot_id = saved.get("pilot_id")
        require(bool(pilot_id), "No v3 pilot to monitor")
        run = client.rl.runs.retrieve(pilot_id)
        require(run.agent_id == PROJECT_ID and run.bench_id == saved.get("bench_id") and
                run.base_model_slug == MODEL, "Pilot run identity changed")
        steps = list(client.rl.runs.list_step_summaries(pilot_id))
        attempted = sum(row.trajectory_count for row in steps)
        _, by_run = posted_costs(client)
        posted = Decimal(str(by_run.get(pilot_id, 0)))
        breached = (attempted > PILOT_ROLLOUT_ALLOWANCE or
                    posted > PHASE_CAPS["pilot"])
        cancelled = False
        if (breached and args.cancel_on_limit and
                run.status not in {"succeeded", "failed", "cancelled"}):
            client.rl.runs.cancel(pilot_id)
            cancelled = True
        print(json.dumps({"pilot_id": pilot_id, "status": run.status,
                          "attempted_rollouts": attempted,
                          "posted_run_credits": str(posted),
                          "allowance_breached": breached,
                          "cancel_requested": cancelled,
                          "billing_may_lag": True,
                          "provider_side_auto_stop": False}, indent=2))


if __name__ == "__main__":
    main()
