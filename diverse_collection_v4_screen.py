"""Budgeted native wiring and 32-state × 8-response v4 signal screen.

No cloud work runs on import. Paid commands are explicit: ``diagnose``,
``upload``, and ``submit-samples``. This module cannot launch training. A
passing screen is evidence to consider a separate, freshly priced pilot.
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
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, RateLimitError
from trajectory.lib import DockerfileBuild, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.harness import game_from_state
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              checked_client, posted_costs, runtime_digest,
                              source_checkpoint)
from diverse_collection_v3.reward import grade_response
from diverse_collection_v3_pilot import (HOLDS as V3_HOLDS,
                                         PROJECT_ID, USER_REPORTED_ANCHOR,
                                         amount, fresh_wallet, require)
from diverse_collection_v4.harness import REWARD_NAME
from diverse_collection_v4.packaging import stage_runtime
from diverse_collection_v4.selection import COUNTS, selected_ids, selected_state
from diverse_collection_v4.spec import SPEC_NAME, build_spec, task_spec
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from prompt_v14 import observation


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v4-postbreak-screen-state.json"
REPORT = ROOT / "diverse_v4_postbreak_native_sample_report.json"
BASELINE_REPORT = ROOT / "diverse_v3_foulguard_native_sample_report.json"
DIAGNOSTICS = (("train", 1), ("train", 2), ("test", 1), ("test", 2))
TRAIN_STATES = 2 * COUNTS["train"]
TEST_STATES = 2 * COUNTS["test"]
SAMPLES_PER_STATE = 8
SAMPLE_ROLLOUTS = (TRAIN_STATES + TEST_STATES) * SAMPLES_PER_STATE

# The user's 542.04 wallet report predates all these possible debits. The v3
# 3-step pilot is abandoned, so its 70-credit allowance is reused as the v4
# future-pilot reserve; it is not double-reserved. Conservative old v3 phase
# allowances remain reserved even if some charges have since settled.
HOLDS = {**V3_HOLDS,
         "v3_diagnostic_upload_sample_since_anchor": Decimal("14"),
         "v14_smoke_since_anchor": Decimal("0.22")}
PHASE_CAPS = {"diagnostic": Decimal("9"), "upload": Decimal("3"),
              "sample": Decimal("2"), "future_pilot_reserve": Decimal("70")}
PHASES = tuple(PHASE_CAPS)

# The corrected v3 diagnostics used the same source tables and actor model.
# Their posted bills are only a pricing fallback, never v4 skill evidence.
PRIOR_V3_DIAGNOSTIC_EVAL_IDS = {
    ("train", 1): "evr_e4ecc9651c0c4faca1a34cfbc95808f7",
    ("train", 2): "evr_1589acd2f5d649ba852b4a1be242d3fd",
    ("test", 1): "evr_455723c156a549489709af61b61c0c01",
    ("test", 2): "evr_af34d13a4cda4085b145b9f08b0417a1",
}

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


def wallet_quote(balance: object, phase: str,
                 *, user_anchor: bool = False) -> dict:
    """Reserve pending holds, v4 phases, and old phase allowances."""
    require(phase in PHASE_CAPS, "Unknown v4 budget phase")
    wallet = amount(balance)
    # Diagnostics and the upload may be unsettled even after a fresh wallet
    # refresh. Keep every phase allowance until a separately audited budget
    # replaces this conservative quote.
    phases = PHASE_CAPS
    reserved = sum(HOLDS.values(), Decimal(0)) + sum(phases.values(), Decimal(0))
    remaining = wallet - reserved
    return {
        "wallet_balance_credits": str(wallet),
        "pending_commitments_credits": {name: str(value)
                                        for name, value in HOLDS.items()},
        "v4_phase_allowances_credits": {name: str(value)
                                         for name, value in phases.items()},
        "uncommitted_after_all_holds_credits": str(remaining),
        "passes": remaining >= 0,
        "wallet_source": ("user-reported 2026-11-26 anchor; not a current balance"
                          if user_anchor else
                          "caller-supplied balance; freshness not verified"),
        "posted_ledger_subtracted_again": False,
        "provider_dollar_or_rollout_autostop": False,
        "conservative_settled_hold_note":
            "A fresh wallet may already include some held charges; these "
            "unchanged allowances can block work but never increase spendable credit.",
    }


def budget_gate(balance: object, checked_at: str | None, phase: str,
                *, user_anchor: bool = False) -> tuple[Decimal, dict]:
    if user_anchor:
        require(phase in {"diagnostic", "upload", "sample"},
                "The old wallet anchor cannot authorize an optimizer run")
        require(checked_at is None,
                "Do not attach an invented fresh timestamp to the wallet anchor")
        wallet = amount(balance)
        require(wallet == USER_REPORTED_ANCHOR,
                "Wallet anchor must match the user's 542.04-credit report")
    else:
        wallet = fresh_wallet(balance, checked_at)
    quote = wallet_quote(wallet, phase, user_anchor=user_anchor)
    if not user_anchor:
        quote["wallet_source"] = "fresh provider UI check"
    require(quote["passes"], f"Wallet does not cover v4 held allowances: {quote}")
    return wallet, quote


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    """Serialize diagnostic claims because that SDK call has no idempotency key."""
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v4-screen-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def validate_local_spec() -> None:
    """Catch known SDK task-tag limits before any paid request is claimed."""
    spec = build_spec()
    require(len(spec.tasks) == TRAIN_STATES + TEST_STATES,
            "Local v4 screen task count changed")
    for task in spec.tasks:
        require(all(1 <= len(tag) <= 64 for tag in task.tags),
                f"V4 task tag exceeds Trajectory's 64-character limit: {task.name}")


def identity() -> dict:
    validate_local_spec()
    return {"spec_name": SPEC_NAME, "project_id": PROJECT_ID,
            "model": MODEL, "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest()}


def checked_state() -> dict:
    expected = identity()
    saved = read_state()
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved v4 screen state has a different {key}")
    return {**expected, **saved}


def request_key(operation: str, digest: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{SPEC_NAME}/{digest}/{SOURCE_CHECKPOINT_ID}/{operation}"))


def checked_project(client: Client) -> None:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    source_checkpoint(client, PROJECT_ID)


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple[str, int]], str]:
    """Check every cloud task, split, original source ID, and runtime."""
    spec = client.specs.retrieve(bench_id)
    expected = build_spec()
    require(spec.agent_id == PROJECT_ID and spec.name == expected.name and
            spec.description == expected.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Uploaded v4 spec is not the exact ready 32-state screen")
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
                f"Cloud v4 task differs: {item.label}")
        seen.add(key)
        runtimes.add(item.runtime_id)
        source_id = int(item.label.split("-repeat-")[0].rsplit("-source-", 1)[1])
        mapping[item.task_id] = (item.split, source_id)
    require(seen == set(labels) and len(runtimes) == 1 and
            len(mapping) == TRAIN_STATES + TEST_STATES,
            "Uploaded v4 spec has missing tasks or mixed runtimes")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and bool(runtime[0].content_hash),
            "Uploaded v4 runtime content hash is absent")
    return mapping, runtime[0].content_hash


def replay_native(item, detail, split: str, source_id: int) -> dict:
    """Independently replay an exact native actor reply through Game.play."""
    state = selected_state(source_id, split)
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
            "Native v4 prompt or actor reply differs from the v14 playable protocol")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing native v4 full-game reward component")
    grade = grade_response(messages[2].content, state)
    expected = {"task_id": source_id, "split": split, "repeat_index": 0,
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"], **grade.summary()}
    expected = json.loads(json.dumps(expected))  # tuples become JSON arrays
    explanation = json.loads(components[0].explanation)
    require(explanation == expected and
            math.isclose(float(item.reward), grade.reward, abs_tol=1e-6) and
            math.isclose(float(components[0].value), grade.reward, abs_tol=1e-6),
            "Native v4 reward differs from physical Game.play replay")
    action = (parse_shot(messages[2].content, state).payload
              if grade.schema_valid else None)
    return {"trajectory_id": item.trajectory_id, "split": split,
            "state_index": source_id, "state_sha256": state["state_sha256"],
            "scenario": state["scenario"], "reward": grade.reward,
            "winner": grade.winner, "schema_valid": grade.schema_valid,
            "first_shot_foul": grade.kind == "first_shot_foul",
            "tactical_kind": grade.tactical_kind,
            "tactical_metrics": grade.tactical_metrics, "action": action}


def signal_summary(rows: list[dict]) -> dict:
    """Predeclared full post-break signal gate; fouls cannot create variation."""
    expected = {(split, source_id) for split in ("train", "test")
                for source_id in selected_ids(split)}
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["state_index"])].append(row)
    require(set(groups) == expected and
            all(len(group) == SAMPLES_PER_STATE for group in groups.values()),
            "Native v4 screen lacks eight replies for every frozen state")
    require(len(rows) == SAMPLE_ROLLOUTS and
            len({row["trajectory_id"] for row in rows}) == SAMPLE_ROLLOUTS,
            "Native v4 screen has duplicate or missing trajectories")
    require({row["state_sha256"] for row in rows if row["split"] == "train"}
            .isdisjoint({row["state_sha256"] for row in rows
                         if row["split"] == "test"}),
            "Train and held-out tables overlap")
    valid = [row for row in rows if row["schema_valid"]]
    first_shot_fouls = [row for row in valid if row.get("first_shot_foul")]
    metrics = []
    for (split, source_id), group in sorted(groups.items()):
        state = selected_state(source_id, split)
        require(all(row["state_sha256"] == state["state_sha256"] and
                    row["scenario"] == state["scenario"] for row in group),
                "V4 row source identity differs from frozen state")
        legal = [row for row in group if row["schema_valid"]]
        clean = [row for row in legal if not row.get("first_shot_foul")]
        spread = (max(row["reward"] for row in clean) -
                  min(row["reward"] for row in clean)) if clean else 0.0
        clean_actions = {json.dumps(row["action"], sort_keys=True)
                         for row in clean}
        winners = {row["winner"] for row in clean}
        material = len(clean_actions) >= 2 and spread >= .02
        outcome = state["turn"] in winners and 1 - state["turn"] in winners
        metrics.append({"split": split, "state_index": source_id,
                        "scenario": state["scenario"],
                        "schema_valid": len(legal), "clean_shots": len(clean),
                        "distinct_clean_actions": len(clean_actions),
                        "clean_hybrid_reward_spread": round(spread, 6),
                        "clean_material_variation": material,
                        "clean_terminal_winner_variation": outcome,
                        "joint_clean_signal": material and outcome})
    train = [row for row in metrics if row["split"] == "train"]
    material_by_scenario = Counter(row["scenario"] for row in train
                                   if row["clean_material_variation"])
    outcome_by_scenario = Counter(row["scenario"] for row in train
                                  if row["clean_terminal_winner_variation"])
    joint_by_scenario = Counter(row["scenario"] for row in train
                                if row["joint_clean_signal"])
    defense = {split: {row["state_sha256"] for row in valid
                       if row["split"] == split and row["scenario"] == "safety" and
                       not row.get("first_shot_foul") and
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
                    not row.get("first_shot_foul") and
                    row["tactical_kind"] == "retained_called_pot" and
                    row["action"].get("side_spin", 0) != 0 and
                    row["tactical_metrics"].get("positive_spin_gain", 0) > .02}
            for split in ("train", "test")}
    gates = {
        "all_256_native_env_done": len(rows) == SAMPLE_ROLLOUTS,
        "at_least_95_percent_schema_valid": len(valid) / SAMPLE_ROLLOUTS >= .95,
        "at_least_seven_train_states_with_clean_material_variation":
            sum(material_by_scenario.values()) >= 7,
        "at_least_seven_train_states_with_clean_terminal_winner_variation":
            sum(outcome_by_scenario.values()) >= 7,
        "at_least_seven_train_states_with_joint_clean_signal":
            sum(joint_by_scenario.values()) >= 7,
        "at_least_three_clean_material_states_per_scenario": all(
            material_by_scenario[name] >= 3 for name in ("safety", "position")),
        "at_least_three_clean_winner_states_per_scenario": all(
            outcome_by_scenario[name] >= 3 for name in ("safety", "position")),
        "at_least_three_joint_clean_signal_states_per_scenario": all(
            joint_by_scenario[name] >= 3 for name in ("safety", "position")),
        "physical_clean_defense_in_two_train_one_test_state":
            len(defense["train"]) >= 2 and len(defense["test"]) >= 1,
        "useful_side_spin_in_two_train_one_test_state":
            len(spin["train"]) >= 2 and len(spin["test"]) >= 1,
    }
    return {"native_rollouts": len(rows), "schema_valid": len(valid),
            "first_shot_fouls": len(first_shot_fouls),
            "first_shot_fouls_by_scenario": dict(Counter(row["scenario"]
                                                        for row in first_shot_fouls)),
            "train_states_with_clean_material_variation":
            sum(material_by_scenario.values()),
            "train_states_with_clean_terminal_winner_variation":
            sum(outcome_by_scenario.values()),
            "train_states_with_joint_clean_signal": sum(joint_by_scenario.values()),
            "material_by_scenario": dict(material_by_scenario),
            "outcome_by_scenario": dict(outcome_by_scenario),
            "joint_by_scenario": dict(joint_by_scenario),
            "distinct_clean_safety_states":
            {split: len(states) for split, states in defense.items()},
            "distinct_declared_safety_states":
            {split: len(states) for split, states in declared_safety.items()},
            "distinct_useful_side_spin_states":
            {split: len(states) for split, states in spin.items()},
            "per_state": metrics, "gates": gates, "passes": all(gates.values())}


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
            "Sample eval differs from pinned step-49, temp-1, 32×8 v4 protocol")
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
            {item.trajectory_id for item in rewards} ==
            {item.trajectory_id for item in items} and
            Counter(item.task_id for item in items) ==
            {task_id: SAMPLES_PER_STATE for task_id in mapping},
            "Sample eval lacks exactly eight unique trajectories per task")

    def audit_item(item) -> dict:
        require(item.status == "completed" and item.termination_reason == "ENV_DONE",
                "Sample eval includes a non-native ending")
        split, source_id = mapping[item.task_id]
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = replay_native(item, detail, split, source_id)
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
    return {"version": "diverse-v4-postbreak-native-sample-v1",
            "bench_id": bench_id, "eval_id": eval_id,
            "cloud_runtime_content_hash": cloud_hash,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest(), "summary": summary,
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def diagnostic_audit(client: Client, diagnostic_id: str,
                     split: str, source_id: int) -> dict:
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
    return {**replay_native(item, detail, split, source_id),
            "diagnostic_id": diagnostic_id, "eval_run_id": report.eval_run_id}


def audit_all_diagnostics(client: Client, saved: dict) -> dict:
    records = saved.get("diagnostics", {})
    require(set(records) == {str(i) for i in range(len(DIAGNOSTICS))},
            "All four v4 diagnostic receipts are required")
    rows = []
    for i, (split, source_id) in enumerate(DIAGNOSTICS):
        diagnostic_id = records[str(i)].get("id")
        require(bool(diagnostic_id), f"V4 diagnostic {i} has no receipt")
        rows.append(diagnostic_audit(client, diagnostic_id, split, source_id))
    require(len({row["eval_run_id"] for row in rows}) == len(DIAGNOSTICS),
            "Four diagnostics do not have four distinct evaluation bills")
    return {"four_native_wiring_checks": True, "rows": rows,
            "model_skill_screen": False}


def diagnostic_preflight_pricing(by_run: dict[str, object]) -> dict:
    """Conservatively bound four v14 diagnostics from posted v3 analogs."""
    missing = [run_id for run_id in PRIOR_V3_DIAGNOSTIC_EVAL_IDS.values()
               if run_id not in by_run]
    require(not missing, f"Prior v3 diagnostic bills have not posted: {missing}")
    bills = {key: amount(by_run[run_id])
             for key, run_id in PRIOR_V3_DIAGNOSTIC_EVAL_IDS.items()}
    require(all(bill > 0 for bill in bills.values()),
            "Prior v3 diagnostic bills must be positive")
    projected = Decimal(8) * sum(bills.values(), Decimal(0))
    return {"source": "posted_corrected_v3_same_state_price_only",
            "multiplier": "8", "projected_four_diagnostics_credits": str(projected),
            "cap_credits": str(PHASE_CAPS["diagnostic"]),
            "passes": projected <= PHASE_CAPS["diagnostic"]}


def diagnostic_pricing(rows: list[dict], by_run: dict[str, object]) -> dict:
    """Price the balanced 256-shot screen from four posted one-shot bills."""
    require(len(rows) == len(DIAGNOSTICS) and
            {(row["split"], row["state_index"]) for row in rows} ==
            set(DIAGNOSTICS), "Expected exact train/test × scenario diagnostics")
    ids = [row["eval_run_id"] for row in rows]
    require(len(set(ids)) == len(DIAGNOSTICS),
            "Diagnostic eval-run IDs are missing or repeated")
    missing = [run_id for run_id in ids if run_id not in by_run]
    require(not missing, f"V4 diagnostic bills have not posted: {missing}")
    bills = {run_id: amount(by_run[run_id]) for run_id in ids}
    require(all(bill > 0 for bill in bills.values()),
            "All four v4 diagnostic bills must be positive")
    weighted = sum((Decimal(96 if row["split"] == "train" else 32) *
                    bills[row["eval_run_id"]] for row in rows), Decimal(0))
    projected = Decimal(2) * weighted
    return {"eval_run_ids": ids,
            "posted_diagnostic_bills_credits":
            {run_id: str(bills[run_id]) for run_id in ids},
            "posted_diagnostic_total_credits": str(sum(bills.values(), Decimal(0))),
            "weighted_256_shot_reference_credits": str(weighted),
            "projected_256_shot_credits_2x": str(projected),
            "largest_diagnostic_bill_credits": str(max(bills.values())),
            "sample_cap_credits": str(PHASE_CAPS["sample"]),
            "passes_sample_cap": projected <= PHASE_CAPS["sample"]}


def sample_pricing(rows: list[dict], by_run: dict[str, object]) -> dict:
    """Use v4 posted bills at 2× or max(v3/v4 posted) analog bills at 4×."""
    require(len(rows) == len(DIAGNOSTICS) and
            {(row["split"], row["state_index"]) for row in rows} ==
            set(DIAGNOSTICS), "Expected exact v4 diagnostic rows")
    current = {(row["split"], row["state_index"]): row["eval_run_id"]
               for row in rows}
    require(len(set(current.values())) == len(DIAGNOSTICS),
            "V4 diagnostic eval-run IDs are missing or repeated")
    if all(run_id in by_run for run_id in current.values()):
        pricing = diagnostic_pricing(rows, by_run)
        source, multiplier = "posted_v4_diagnostics", Decimal(2)
    else:
        analog_rows = []
        analog_bills = dict(by_run)
        for key, prior_id in PRIOR_V3_DIAGNOSTIC_EVAL_IDS.items():
            require(prior_id in by_run,
                    f"Prior v3 analog bill has not posted: {prior_id}")
            old_bill = amount(by_run[prior_id])
            current_id = current[key]
            current_bill = (amount(by_run[current_id])
                            if current_id in by_run else Decimal(0))
            analog_bills[prior_id] = max(old_bill, current_bill)
            analog_rows.append({"split": key[0], "state_index": key[1],
                                "eval_run_id": prior_id})
        pricing = diagnostic_pricing(analog_rows, analog_bills)
        source, multiplier = "max_posted_v3_v4_same_state_price_only", Decimal(4)
    approved = multiplier * amount(pricing["weighted_256_shot_reference_credits"])
    return {**pricing, "price_reference_source": source,
            "price_reference_multiplier": str(multiplier),
            "current_v4_diagnostic_bills_pending":
            [run_id for run_id in current.values() if run_id not in by_run],
            "approved_projection_credits": str(approved),
            "passes_sample_cap": approved <= PHASE_CAPS["sample"]}


def baseline_v3_comparison(summary: dict) -> dict | None:
    """Report the same 32 frozen tables under v13; never count as v4 evidence."""
    if not BASELINE_REPORT.is_file():
        return None
    prior = json.loads(BASELINE_REPORT.read_text())
    require(prior.get("version") == "diverse-v3-native-sample-v1" and
            prior.get("eval_id") == "evr_c7db2490970e41a4ab915e45f2a0fd66",
            "Local v3 comparison report is not the pinned native screen")
    rows = [row for row in prior["rows"]
            if row["scenario"] in {"safety", "position"} and
            row["state_index"] in selected_ids(row["split"])]
    old = signal_summary(rows)
    return {"source_eval_id": prior["eval_id"], "source_prompt": "v13",
            "old_joint_clean_signal_states": old["train_states_with_joint_clean_signal"],
            "old_joint_by_scenario": old["joint_by_scenario"],
            "new_joint_clean_signal_states": summary["train_states_with_joint_clean_signal"],
            "new_joint_by_scenario": summary["joint_by_scenario"],
            "new_exceeds_old_joint_count":
                summary["train_states_with_joint_clean_signal"] >
                old["train_states_with_joint_clean_signal"],
            "old_useful_spin_states": old["distinct_useful_side_spin_states"],
            "new_useful_spin_states": summary["distinct_useful_side_spin_states"],
            "comparison_is_descriptive_not_a_promotion_gate": True}


def stage_budget(args, phase: str) -> tuple[Decimal, dict]:
    require(args.wallet_balance is not None, "--wallet-balance is required")
    return budget_gate(args.wallet_balance, args.wallet_checked_at, phase,
                       user_anchor=args.wallet_anchor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "diagnose",
                                            "diagnostics-report", "upload",
                                            "submit-samples", "samples-report"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="Fresh provider UI timestamp, ISO8601 UTC")
    parser.add_argument("--wallet-anchor", action="store_true",
                        help="Use the held 542.04 report for finite diagnostics/upload/samples")
    parser.add_argument("--phase", choices=PHASES, default="diagnostic")
    parser.add_argument("--case", type=int, choices=range(len(DIAGNOSTICS)))
    parser.add_argument("--bench-id")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"identity": identity(), "diagnostics": DIAGNOSTICS,
                          "sample_tasks": TRAIN_STATES + TEST_STATES,
                          "sample_rollouts": SAMPLE_ROLLOUTS,
                          "sample_options": EVAL_OPTIONS,
                          "wallet_anchor_quote":
                          wallet_quote(USER_REPORTED_ANCHOR, "diagnostic",
                                       user_anchor=True),
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "budget":
        require(args.wallet_balance is not None, "--wallet-balance is required")
        print(json.dumps(wallet_quote(args.wallet_balance, args.phase,
                                      user_anchor=args.wallet_anchor), indent=2))
        return
    saved = checked_state()
    client = checked_client()
    checked_project(client)
    links = PlatformLinks(ORG)
    if args.command == "diagnose":
        require(args.case is not None, "diagnose requires --case")
        _, quote = stage_budget(args, "diagnostic")
        _, by_run = posted_costs(client)
        preflight = diagnostic_preflight_pricing(by_run)
        require(preflight["passes"], f"V4 diagnostic preflight exceeds cap: {preflight}")
        split, source_id = DIAGNOSTICS[args.case]
        with tempfile.TemporaryDirectory(prefix="pool-v4-diagnostic-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before diagnostic submission")
            task = task_spec(source_id, split).model_copy(
                update={"runtime": DockerfileBuild("Dockerfile")})
            with locked_state():
                saved = checked_state()
                record = saved.setdefault("diagnostics", {}).setdefault(str(args.case), {})
                if record.get("id"):
                    print(json.dumps({"diagnostic_id": record["id"],
                                      "existing": True}, indent=2))
                    return
                require(not record.get("submitted"),
                        "Diagnostic receipt is ambiguous; inspect provider before retrying")
                record["submitted"] = True
                write_state(saved)
            try:
                receipt = start_task_diagnostic(
                    client, task, agent_id=PROJECT_ID, root=root,
                    base_model_slug=MODEL,
                    options={key: value for key, value in EVAL_OPTIONS.items()
                             if not key.startswith("val_")})
            except RateLimitError as exc:
                if "concurrency_limit_exceeded" not in str(exc):
                    raise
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
                          "case": args.case, "price_preflight": preflight,
                          "wallet_gate": quote}, indent=2))
        return
    if args.command == "diagnostics-report":
        report = audit_all_diagnostics(client, saved)
        _, by_run = posted_costs(client)
        report["pricing"] = sample_pricing(report["rows"], by_run)
        if args.wallet_balance is not None:
            _, report["wallet_gate"] = stage_budget(args, "sample")
        print(json.dumps(report, indent=2))
        return
    if args.command == "upload":
        _, quote = stage_budget(args, "upload")
        audit_all_diagnostics(client, saved)
        if saved.get("bench_id"):
            print(json.dumps({"bench_id": saved["bench_id"],
                              "existing": True}, indent=2))
            return
        with tempfile.TemporaryDirectory(prefix="pool-v4-upload-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before v4 upload")
            spec = build_spec()
            key = request_key("upload/32-states", saved["runtime_sha256"])
            operation = start_push(client, spec, agent_id=PROJECT_ID, root=root,
                                   build_images=True, idempotency_key=key)
            result = operation.result(timeout=45 * 60)
            bench_id = result.status.bench_id
            require(bool(bench_id), "V4 upload finished without spec ID")
        mapping, cloud_hash = verify_spec(client, bench_id)
        require(len(mapping) == TRAIN_STATES + TEST_STATES,
                "Uploaded v4 task count changed")
        saved = checked_state()
        require(saved.get("bench_id") in (None, bench_id),
                "V4 upload returned a different spec than pinned state")
        saved["bench_id"] = bench_id
        saved["cloud_runtime_content_hash"] = cloud_hash
        write_state(saved)
        print(json.dumps({"bench_id": bench_id,
                          "url": links.spec(PROJECT_ID, bench_id),
                          "wallet_gate": quote}, indent=2))
        return
    if args.command == "submit-samples":
        _, quote = stage_budget(args, "sample")
        audit_all_diagnostics(client, saved)
        bench_id = args.bench_id or saved.get("bench_id")
        require(bench_id and saved.get("bench_id") == bench_id,
                "submit-samples needs the uploaded v4 --bench-id")
        mapping, cloud_hash = verify_spec(client, bench_id)
        require(len(mapping) == TRAIN_STATES + TEST_STATES and
                saved.get("cloud_runtime_content_hash") == cloud_hash,
                "Cloud v4 runtime content changed")
        _, by_run = posted_costs(client)
        diagnostics = audit_all_diagnostics(client, saved)
        pricing = sample_pricing(diagnostics["rows"], by_run)
        require(pricing["passes_sample_cap"],
                f"Conservative v4 sample price projects over 2-credit cap: {pricing}")
        if saved.get("eval_id"):
            print(json.dumps({"eval_id": saved["eval_id"],
                              "existing": True}, indent=2))
            return
        receipt = client.evals.create(
            bench_id=bench_id, base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            task_split="all", options=EVAL_OPTIONS,
            display_name="V4 step49 post-break native signal, 32x8 temp1",
            idempotency_key=request_key(f"sample/{bench_id}",
                                        saved["runtime_sha256"]))
        saved["eval_id"] = receipt.eval_run_id
        saved["diagnostic_pricing"] = pricing
        saved["sample_projection_credits"] = pricing["approved_projection_credits"]
        write_state(saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": links.evaluation(saved["eval_id"]),
                          "projected_credits": pricing["approved_projection_credits"],
                          "wallet_gate": quote,
                          "provider_dollar_or_rollout_autostop": False}, indent=2))
        return
    if args.command == "samples-report":
        require(saved.get("bench_id") and saved.get("eval_id"),
                "No submitted v4 native sample screen")
        require(not args.output.exists(),
                "Refusing to overwrite the v4 native sample report")
        report = sample_report(client, saved["bench_id"], saved["eval_id"])
        require(report["cloud_runtime_content_hash"] ==
                saved.get("cloud_runtime_content_hash") and
                report["runtime_sha256"] == saved["runtime_sha256"],
                "V4 sample report runtime differs from submitted runtime")
        report["v3_same_states_comparison"] = baseline_v3_comparison(report["summary"])
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        saved["sample_report_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
        write_state(saved)
        print(json.dumps({"report": str(args.output.resolve()),
                          "summary": report["summary"],
                          "v3_comparison": report["v3_same_states_comparison"],
                          "url": links.evaluation(saved["eval_id"])}, indent=2))


if __name__ == "__main__":
    main()
