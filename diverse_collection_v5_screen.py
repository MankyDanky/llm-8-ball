"""Capped native v5 signal screen; no training is started by this module.

Commands with a cloud write are explicit: diagnose, upload, submit-samples.
The screen samples 108 distinct states four times each at temperature one.
All prices are planning ceilings, not provider-enforced dollar stops.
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
from diverse_collection_v3_pilot import PROJECT_ID, amount, require
from diverse_collection_v5.harness import REWARD_NAME
from diverse_collection_v5.packaging import stage_runtime
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.selection import selected_state
from diverse_collection_v5.spec import build_spec, task_spec
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from prompt_v14 import observation


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v5-screen-state.json"
REPORT = ROOT / "diverse_v5_native_sample_report.json"
SCREEN = build_spec(train_per_scenario=2, test_per_scenario=2,
                    rare_train_repeats=1)
TASKS = tuple(SCREEN.tasks)
SAMPLES_PER_STATE = 4
SAMPLE_ROLLOUTS = len(TASKS) * SAMPLES_PER_STATE
SCREEN_CAP = Decimal("2")
WALLET_ANCHOR = Decimal("542.04")
HELD_OTHER_WORK = Decimal("509.3128")
PRIOR_V4_DIAGNOSTIC_EVAL_IDS = (
    "evr_b5b87c16875a4671b67d1ad072b3e4c5",
    "evr_4e4e53b7e3864d4da587b260ed8da2d7",
    "evr_1cfdda5b0bb549e1947cea63873d25a0",
    "evr_3a14e2e89bd24d90bd54817814c6fa3a",
)
UNCOMMITTED_AFTER_SCREEN = WALLET_ANCHOR - HELD_OTHER_WORK - SCREEN_CAP
require(len(TASKS) == 108 and SAMPLE_ROLLOUTS == 432 and
        UNCOMMITTED_AFTER_SCREEN >= 0,
        "V5 screen size or conservative budget changed")


def _diagnostics() -> tuple[tuple[str, str, int], ...]:
    scenarios = ("broad_open", "hard_no_clear", "bih_open", "break")
    chosen = []
    for scenario in scenarios:
        split = "train" if scenario in ("broad_open", "hard_no_clear") else "test"
        ref = next(item for item in TASKS
                   if item.split == split and f"scenario-{scenario}" in item.tags)
        source = ref.name.split("-")[2]
        source_id = int(ref.name.split("-")[3])
        chosen.append((split, source, source_id))
    for split in ("train", "test"):
        for scenario in ("safety", "position"):
            ref = next(item for item in TASKS
                       if item.split == split and
                       f"scenario-{scenario}" in item.tags)
            chosen.append((split, "v1", int(ref.name.split("-")[3])))
    return tuple(chosen)


DIAGNOSTICS = _diagnostics()
EVAL_OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_num_tasks": len(TASKS),
    "val_trajectories_per_task": SAMPLES_PER_STATE,
    "val_max_concurrent_trajectories": 8,
}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v5-screen-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def identity() -> dict:
    require(all(1 <= len(tag) <= 64 for task in TASKS for tag in task.tags),
            "V5 task tag exceeds 64 characters")
    return {"spec_name": SCREEN.name, "project_id": PROJECT_ID,
            "model": MODEL, "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest()}


def checked_state() -> dict:
    expected = identity()
    saved = read_state()
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved v5 screen state has a different {key}")
    return {**expected, **saved}


def request_key(operation: str, digest: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{SCREEN.name}/{digest}/{SOURCE_CHECKPOINT_ID}/{operation}"))


def checked_project(client: Client) -> None:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    source_checkpoint(client, PROJECT_ID)


def budget_quote() -> dict:
    return {"wallet_anchor_credits": str(WALLET_ANCHOR),
            "wallet_anchor_reported_at_utc": "2026-11-27T00:56:55Z",
            "other_held_credits": str(HELD_OTHER_WORK),
            "v5_screen_ceiling_credits": str(SCREEN_CAP),
            "uncommitted_after_screen_ceiling_credits":
                str(UNCOMMITTED_AFTER_SCREEN),
            "posted_ledger_subtracted_again": False,
            "wallet_is_currently_fresh": False,
            "provider_dollar_or_rollout_autostop": False}


def _tag_identity(task) -> tuple[str, str, int, int]:
    parts = task.name.split("-")
    require(len(parts) == 6 and parts[0] == "v5" and parts[4] == "repeat",
            f"Bad v5 task identity: {task.name}")
    return parts[1], parts[2], int(parts[3]), int(parts[5])


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple], str]:
    spec = client.specs.retrieve(bench_id)
    require(spec.agent_id == PROJECT_ID and spec.name == SCREEN.name and
            spec.description == SCREEN.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Uploaded v5 spec differs or is not ready")
    expected = {(item.split, item.name): item for item in TASKS}
    mapping, seen, runtimes = {}, set(), set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        key = (item.split, item.label)
        local = expected.get(key)
        require(local is not None and key not in seen and item.task_id and
                item.task_id not in mapping and item.runtime_id and
                item.build_status == "ready" and
                item.run_command == local.run_command and
                {tag.label for tag in item.task_categories or []} == set(local.tags),
                f"Uploaded v5 task differs: {item.label}")
        seen.add(key)
        runtimes.add(item.runtime_id)
        mapping[item.task_id] = _tag_identity(local)
    require(seen == set(expected) and len(mapping) == len(TASKS) and
            len(runtimes) == 1,
            "Uploaded v5 spec has missing tasks or mixed runtimes")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and bool(runtime[0].content_hash),
            "Uploaded v5 runtime content hash missing")
    return mapping, runtime[0].content_hash


def replay_native(item, detail, identity_tuple: tuple) -> dict:
    split, source, source_id, repeat_index = identity_tuple
    state = selected_state(source, source_id, split)
    require(item.termination_reason == "ENV_DONE" and item.reward is not None and
            detail.trajectory_id == item.trajectory_id and
            len(detail.steps or []) == 1 and not detail.steps[0].has_error,
            "Missing native ENV_DONE one-shot actor trajectory")
    messages = detail.steps[0].messages or []
    require(len(messages) == 3 and
            [message.role for message in messages] ==
            ["system", "user", "assistant"] and
            messages[0].content == SYSTEM_PROMPT and
            messages[1].content == observation(game_from_state(state),
                                               state["shot_index"]) and
            isinstance(messages[2].content, str),
            "Native v5 prompt or actor reply differs from playable protocol")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing native v5 reward component")
    grade = grade_response(messages[2].content, state)
    expected = {"source": source, "source_task_id": source_id,
                "split": split, "repeat_index": repeat_index,
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"], **grade.summary()}
    expected = json.loads(json.dumps(expected))
    require(json.loads(components[0].explanation) == expected and
            math.isclose(float(item.reward), grade.reward, abs_tol=1e-6) and
            math.isclose(float(components[0].value), grade.reward, abs_tol=1e-6),
            "Native v5 reward differs from physical Game.play replay")
    action = (parse_shot(messages[2].content, state).payload
              if grade.schema_valid else None)
    return {"trajectory_id": item.trajectory_id, "split": split,
            "source": source, "source_task_id": source_id,
            "repeat_index": repeat_index, "scenario": state["scenario"],
            "state_sha256": state["state_sha256"], "reward": grade.reward,
            "winner": grade.winner, "schema_valid": grade.schema_valid,
            "first_shot_foul": grade.kind == "first_shot_foul",
            "tactical_kind": grade.tactical_kind,
            "tactical_metrics": grade.tactical_metrics, "action": action}


def diagnostic_audit(client: Client, diagnostic_id: str,
                     identity_tuple: tuple) -> dict:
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
    return {**replay_native(item, detail, (*identity_tuple, 0)),
            "diagnostic_id": diagnostic_id, "eval_run_id": report.eval_run_id}


def audit_diagnostics(client: Client, saved: dict) -> list[dict]:
    records = saved.get("diagnostics", {})
    require(set(records) == {str(i) for i in range(len(DIAGNOSTICS))},
            "All eight v5 diagnostic receipts are required")
    rows = []
    for i, identity_tuple in enumerate(DIAGNOSTICS):
        diagnostic_id = records[str(i)].get("id")
        require(bool(diagnostic_id), f"V5 diagnostic {i} has no receipt")
        rows.append(diagnostic_audit(client, diagnostic_id, identity_tuple))
    require(len({row["eval_run_id"] for row in rows}) == len(DIAGNOSTICS),
            "Diagnostics do not have distinct evaluation bills")
    return rows


def posted_diagnostic_projection(rows: list[dict], by_run: dict) -> dict:
    require(all(run_id in by_run for run_id in PRIOR_V4_DIAGNOSTIC_EVAL_IDS),
            "Prior v4 same-prompt one-shot price references have not posted")
    analog = [amount(by_run[run_id]) for run_id in PRIOR_V4_DIAGNOSTIC_EVAL_IDS]
    require(all(bill > 0 for bill in analog),
            "Need positive prior v4 one-shot bills")
    bills = []
    pending = []
    for row in rows:
        run_id = row["eval_run_id"]
        if run_id in by_run:
            bills.append(amount(by_run[run_id]))
        else:
            pending.append(run_id)
    require(len(rows) == len(DIAGNOSTICS) and
            all(bill > 0 for bill in bills),
            "Need eight audited diagnostic rows and positive posted bills")
    # Fourfold pad over the largest observed diagnostic cost, including
    # long games and different table strata; the hard envelope remains 2.
    reference = max((*analog, *bills))
    projected = Decimal(4) * reference * Decimal(SAMPLE_ROLLOUTS)
    held_diagnostics = Decimal(4) * reference * Decimal(len(DIAGNOSTICS))
    return {"posted_v5_diagnostic_bills_credits": [str(x) for x in bills],
            "pending_v5_diagnostic_eval_bills": pending,
            "prior_v4_same_prompt_bills_credits": [str(x) for x in analog],
            "price_reference_source":
                "max_posted_v4_same_prompt_and_v5_diagnostics",
            "price_reference_credits": str(reference),
            "held_diagnostics_credits_4x": str(held_diagnostics),
            "projected_sample_credits_4x_max_diagnostic": str(projected),
            "screen_ceiling_credits": str(SCREEN_CAP),
            "passes": projected + held_diagnostics <= SCREEN_CAP}


def signal_summary(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["source"], row["source_task_id"])].append(row)
    expected = {_tag_identity(task)[:3] for task in TASKS}
    require(set(groups) == expected and len(rows) == SAMPLE_ROLLOUTS and
            all(len(group) == SAMPLES_PER_STATE for group in groups.values()) and
            len({row["trajectory_id"] for row in rows}) == SAMPLE_ROLLOUTS,
            "Sample does not contain four unique replies per v5 table")
    by_state = []
    for (split, source, source_id), group in sorted(groups.items()):
        state = selected_state(source, source_id, split)
        require(all(row["state_sha256"] == state["state_sha256"] and
                    row["scenario"] == state["scenario"] for row in group),
                "Sample state identity differs from frozen selection")
        valid = [row for row in group if row["schema_valid"]]
        clean = [row for row in valid if not row["first_shot_foul"]]
        spread = (max(row["reward"] for row in clean) -
                  min(row["reward"] for row in clean)) if clean else 0.0
        actions = {json.dumps(row["action"], sort_keys=True) for row in clean}
        valid_actions = {json.dumps(row["action"], sort_keys=True)
                         for row in valid}
        winners = {row["winner"] for row in clean}
        material = len(actions) >= 2 and spread >= .02
        terminal = {state["turn"], 1 - state["turn"]} <= winners
        by_state.append({"split": split, "source": source,
                         "source_task_id": source_id,
                         "scenario": state["scenario"],
                         "schema_valid": len(valid),
                         "first_shot_fouls": sum(
                             row["first_shot_foul"] for row in group),
                         "distinct_valid_actions": len(valid_actions),
                         "duplicate_valid_action_responses":
                             len(valid) - len(valid_actions),
                         "all_four_same_valid_action":
                             len(valid) == SAMPLES_PER_STATE and
                             len(valid_actions) == 1,
                         "clean_shots": len(clean),
                         "distinct_clean_actions": len(actions),
                         "clean_hybrid_reward_spread": round(spread, 6),
                         "clean_material_variation": material,
                         "clean_terminal_winner_variation": terminal,
                         "joint_clean_signal": material and terminal})
    scenario = {}
    for name in sorted({row["scenario"] for row in by_state}):
        subset = [row for row in by_state if row["scenario"] == name]
        sampled = [row for row in rows if row["scenario"] == name]
        scenario[name] = {
            "states": len(subset), "rollouts": len(sampled),
            "schema_valid": sum(row["schema_valid"] for row in sampled),
            "first_shot_fouls": sum(row["first_shot_foul"] for row in sampled),
            "clean_material_states": sum(row["clean_material_variation"] for row in subset),
            "clean_terminal_winner_states": sum(
                row["clean_terminal_winner_variation"] for row in subset),
            "joint_clean_signal_states": sum(row["joint_clean_signal"] for row in subset),
        }
    by_split_scenario = {}
    for split in ("train", "test"):
        by_split_scenario[split] = {}
        for name in sorted({row["scenario"] for row in by_state
                            if row["split"] == split}):
            subset = [row for row in by_state if row["split"] == split and
                      row["scenario"] == name]
            valid_count = sum(row["schema_valid"] for row in subset)
            duplicate_count = sum(row["duplicate_valid_action_responses"]
                                  for row in subset)
            by_split_scenario[split][name] = {
                "states": len(subset),
                "schema_valid": valid_count,
                "first_shot_fouls": sum(row["first_shot_fouls"]
                                        for row in subset),
                "all_four_same_valid_action_states": sum(
                    row["all_four_same_valid_action"] for row in subset),
                "duplicate_valid_action_responses": duplicate_count,
                "duplicate_valid_action_rate": (
                    round(duplicate_count / valid_count, 6)
                    if valid_count else None),
                "clean_material_states": sum(row["clean_material_variation"]
                                             for row in subset),
                "joint_clean_signal_states": sum(row["joint_clean_signal"]
                                                 for row in subset),
            }
    safety = [row for row in rows if row["scenario"] == "safety" and
              row["schema_valid"] and not row["first_shot_foul"]]
    position = [row for row in rows if row["scenario"] == "position" and
                row["schema_valid"] and not row["first_shot_foul"]]
    defensive = Counter(row["split"] for row in safety
                        if row["tactical_kind"] == "clean_defensive_leave" and
                        row["tactical_metrics"].get("positive_drop", 0) > .02)
    useful_spin = Counter(row["split"] for row in position
                          if row["tactical_kind"] == "retained_called_pot" and
                          row["action"].get("side_spin", 0) != 0 and
                          row["tactical_metrics"].get("positive_spin_gain", 0) > .02)
    joint = {split: [row for row in by_state if row["split"] == split and
                     row["joint_clean_signal"]] for split in ("train", "test")}
    v6_strata = {split: {row["scenario"] for row in joint[split]
                         if row["source"] == "v6"} for split in ("train", "test")}
    schema_valid = sum(row["schema_valid"] for row in rows)
    gates = {
        "all_432_native_env_done": len(rows) == SAMPLE_ROLLOUTS,
        "at_least_95_percent_schema_valid":
            schema_valid / SAMPLE_ROLLOUTS >= .95,
        "at_least_12_train_joint_clean_signal": len(joint["train"]) >= 12,
        "train_joint_spans_5_v6_strata": len(v6_strata["train"]) >= 5,
        "at_least_5_test_joint_clean_signal": len(joint["test"]) >= 5,
        "test_joint_spans_3_v6_strata": len(v6_strata["test"]) >= 3,
        "physical_defense_in_train_and_test_safety":
            defensive["train"] >= 1 and defensive["test"] >= 1,
        "useful_side_spin_in_train_and_test_position":
            useful_spin["train"] >= 1 and useful_spin["test"] >= 1,
    }
    return {"native_rollouts": len(rows), "schema_valid": schema_valid,
            "first_shot_fouls": sum(row["first_shot_foul"] for row in rows),
            "scenarios": scenario,
            "by_split_scenario": by_split_scenario,
            "train_joint_clean_signal_states": len(joint["train"]),
            "test_joint_clean_signal_states": len(joint["test"]),
            "train_joint_v6_strata": sorted(v6_strata["train"]),
            "test_joint_v6_strata": sorted(v6_strata["test"]),
            "safety_declared": sum(row["action"]["intent"] == "safety"
                                   for row in safety),
            "physical_defensive_leaves_by_split": dict(defensive),
            "useful_side_spin_position_by_split": dict(useful_spin),
            "per_state": by_state, "gates": gates,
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
            selection.selected_task_count == len(TASKS) and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in EVAL_OPTIONS.items()),
            "Sample eval differs from pinned step49 temp1 v5 protocol")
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
            "Sample eval lacks four unique trajectories per task")

    def audit_item(item) -> dict:
        require(item.status == "completed" and item.termination_reason == "ENV_DONE",
                "Sample includes a non-native ending")
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = replay_native(item, detail, mapping[item.task_id])
        native_reward = reward_by_id[item.trajectory_id]
        require(native_reward.task_id == item.task_id and
                math.isclose(float(native_reward.reward), row["reward"], abs_tol=1e-6),
                "Eval reward record differs from physical replay")
        return row

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(audit_item, items))
    require(run.reward_mean is not None and
            math.isclose(float(run.reward_mean),
                         math.fsum(row["reward"] for row in rows) / SAMPLE_ROLLOUTS,
                         abs_tol=1e-5),
            "Eval mean differs from physical replay")
    return {"version": "diverse-v5-native-screen-v1",
            "bench_id": bench_id, "eval_id": eval_id,
            "cloud_runtime_content_hash": cloud_hash,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest(),
            "summary": signal_summary(rows),
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "diagnose", "diagnostics-report",
                                            "upload", "submit-samples", "status",
                                            "samples-report"))
    parser.add_argument("--case", type=int, choices=range(len(DIAGNOSTICS)))
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"identity": identity(), "budget": budget_quote(),
                          "diagnostics": DIAGNOSTICS,
                          "sample_tasks": len(TASKS),
                          "sample_rollouts": SAMPLE_ROLLOUTS,
                          "sample_options": EVAL_OPTIONS,
                          "no_cloud_resource_created": True}, indent=2))
        return
    saved = checked_state()
    client = checked_client()
    checked_project(client)
    links = PlatformLinks(ORG)
    if args.command == "diagnose":
        require(args.case is not None, "diagnose requires --case")
        split, source, source_id = DIAGNOSTICS[args.case]
        ref = next(item for item in TASKS if
                   _tag_identity(item) == (split, source, source_id, 0))
        with tempfile.TemporaryDirectory(prefix="pool-v5-diagnostic-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before diagnostic")
            task = ref.model_copy(update={"runtime": DockerfileBuild("Dockerfile")})
            with locked_state():
                saved = checked_state()
                record = saved.setdefault("diagnostics", {}).setdefault(str(args.case), {})
                if record.get("id"):
                    print(json.dumps({"diagnostic_id": record["id"],
                                      "existing": True}, indent=2))
                    return
                require(not record.get("submitted"),
                        "Diagnostic receipt ambiguous; inspect provider before retry")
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
                    saved["diagnostics"][str(args.case)]["submitted"] = False
                    saved["diagnostics"][str(args.case)]["last_error"] = (
                        "concurrency_limit_exceeded")
                    write_state(saved)
                raise RuntimeError("Diagnostic concurrency limit; safe to retry") from exc
        with locked_state():
            saved = checked_state()
            record = saved["diagnostics"][str(args.case)]
            require(record.get("submitted") and not record.get("id"),
                    "Diagnostic claim changed during submission")
            record["id"] = receipt.benchmark_diagnostic_id
            record.pop("last_error", None)
            write_state(saved)
        print(json.dumps({"diagnostic_id": receipt.benchmark_diagnostic_id,
                          "case": args.case, "budget": budget_quote()}, indent=2))
        return
    if args.command == "diagnostics-report":
        rows = audit_diagnostics(client, saved)
        _, by_run = posted_costs(client)
        print(json.dumps({"rows": rows,
                          "pricing": posted_diagnostic_projection(rows, by_run)},
                         indent=2))
        return
    if args.command == "upload":
        audit_diagnostics(client, saved)
        if saved.get("bench_id"):
            print(json.dumps({"bench_id": saved["bench_id"],
                              "existing": True}, indent=2))
            return
        with tempfile.TemporaryDirectory(prefix="pool-v5-upload-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before v5 upload")
            operation = start_push(client, SCREEN, agent_id=PROJECT_ID, root=root,
                                   build_images=True,
                                   idempotency_key=request_key(
                                       "upload/108-states", saved["runtime_sha256"]))
            result = operation.result(timeout=45 * 60)
            bench_id = result.status.bench_id
            require(bool(bench_id), "V5 upload finished without spec ID")
        mapping, cloud_hash = verify_spec(client, bench_id)
        require(len(mapping) == len(TASKS), "Uploaded v5 task count changed")
        saved = checked_state()
        require(saved.get("bench_id") in (None, bench_id),
                "V5 upload returned a different spec")
        saved["bench_id"] = bench_id
        saved["cloud_runtime_content_hash"] = cloud_hash
        write_state(saved)
        print(json.dumps({"bench_id": bench_id,
                          "url": links.spec(PROJECT_ID, bench_id),
                          "budget": budget_quote()}, indent=2))
        return
    if args.command == "submit-samples":
        audit_diagnostics(client, saved)
        bench_id = saved.get("bench_id")
        require(bench_id, "No uploaded v5 screen spec")
        _, cloud_hash = verify_spec(client, bench_id)
        require(saved.get("cloud_runtime_content_hash") == cloud_hash,
                "Cloud v5 runtime content changed")
        rows = audit_diagnostics(client, saved)
        _, by_run = posted_costs(client)
        pricing = posted_diagnostic_projection(rows, by_run)
        require(pricing["passes"],
                f"Conservative v5 sample projection exceeds cap: {pricing}")
        if saved.get("eval_id"):
            print(json.dumps({"eval_id": saved["eval_id"],
                              "existing": True}, indent=2))
            return
        receipt = client.evals.create(
            bench_id=bench_id, base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            task_split="all", options=EVAL_OPTIONS,
            display_name="V5 step49 broad native signal, 108x4 temp1",
            idempotency_key=request_key(f"sample/{bench_id}",
                                        saved["runtime_sha256"]))
        saved["eval_id"] = receipt.eval_run_id
        saved["sample_projection"] = pricing
        write_state(saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": links.evaluation(saved["eval_id"]),
                          "pricing": pricing, "budget": budget_quote()}, indent=2))
        return
    if args.command == "status":
        result = {"bench_id": saved.get("bench_id"),
                  "eval_id": saved.get("eval_id"), "diagnostics": {}}
        for case, record in saved.get("diagnostics", {}).items():
            if record.get("id"):
                status = client.diagnostics.get_status(record["id"])
                result["diagnostics"][case] = {
                    "id": record["id"], "status": status.status}
        if saved.get("eval_id"):
            progress = client.evals.runs.progress(saved["eval_id"])
            result["evaluation"] = {
                "status": progress.status,
                "terminal": progress.terminal_rollouts,
                "remaining": progress.remaining_rollouts,
                "total": progress.total_rollouts,
                "url": links.evaluation(saved["eval_id"])}
        print(json.dumps(result, indent=2))
        return
    if args.command == "samples-report":
        require(saved.get("bench_id") and saved.get("eval_id"),
                "No submitted v5 native sample screen")
        require(not REPORT.exists(), "Refusing to overwrite v5 sample report")
        report = sample_report(client, saved["bench_id"], saved["eval_id"])
        require(report["cloud_runtime_content_hash"] ==
                saved.get("cloud_runtime_content_hash") and
                report["runtime_sha256"] == saved["runtime_sha256"],
                "V5 sample runtime differs from submitted runtime")
        REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        saved["sample_report_sha256"] = hashlib.sha256(REPORT.read_bytes()).hexdigest()
        write_state(saved)
        print(json.dumps({"report": str(REPORT.resolve()),
                          "summary": report["summary"],
                          "url": links.evaluation(saved["eval_id"])}, indent=2))


if __name__ == "__main__":
    main()
