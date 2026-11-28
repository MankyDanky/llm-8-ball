"""Prospective five-step two-probe pilot; ``plan`` is offline only.

Cloud commands are explicit and staged for later review. This module does not
submit anything on import or during ``plan``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.benchmarks import _BenchmarkPackage
from trajectory.lib.platform_links import PlatformLinks

from decision_probe_v2_train.audit import audit_case
from decision_probe_v2_train.harness import REWARD_NAME
from decision_probe_v2_train.packaging import stage_runtime
from decision_probe_v2_train.spec import (DEV_COUNT, EVAL_SPEC_NAME,
                                          EXPLORATORY_COUNT, INDEPENDENT_COUNT,
                                          TRAIN_COUNT, TRAIN_SPEC_NAME,
                                          build_spec, task_spec)
from decision_v10.dataset import (load_pilot_state, pilot_selection,
                                  verify_pilot_source)
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              SOURCE_TRAINING_ID, checked_client, posted_costs,
                              project_id, runtime_digest, source_checkpoint,
                              verified_checkpoint, verify_deployment)
from decision_v12.probe import PROTOCOL_ID


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-decision-probe-v2-train-state.json"
DEFAULT_CALIBRATION = ROOT / "decision_probe_managed_r8_report.json"
DEFAULT_TEACHER = ROOT / "search_teacher_gate_v1_report.json"
R8_RUN_ID = "evr_7df0ecd8c7cb442cafe7b19df5149271"
PRIOR_TRAINING_ID = "trn_fbef1751165a44ce9f1b6a61fcdc2031"
REWARD_COMPONENT = REWARD_NAME
DIAGNOSTICS = (("train", 14), ("test", 0), ("test", 11), ("test", 13))
PILOT_STEPS = 5
BATCH_SIZE = 2
GROUP_SIZE = 4
MAX_CONCURRENT = 12
NOMINAL_TRAIN_ROLLOUTS = PILOT_STEPS * BATCH_SIZE * GROUP_SIZE
# The cancelled v11 run generated 742 trajectories over sampling steps 0-5.
# A completed five-step run has only sampling steps 0-4; retaining the sixth
# historical window in the allowance deliberately overprices the pilot.
PRIOR_FIRST_SIX_SAMPLE_WINDOWS_GENERATED = 742
TRAIN_ROLLOUT_ALLOWANCE = math.ceil(
    PRIOR_FIRST_SIX_SAMPLE_WINDOWS_GENERATED * 1.5)
PILOT_VALIDATION_ROLLOUTS = 2 * EXPLORATORY_COUNT
CEILING_USD = 1000.0
RESERVE_USD = 325.0
COST_FACTOR = 3.0
FUTURE_ROLLOUTS = len(DIAGNOSTICS) + DEV_COUNT + \
    TRAIN_ROLLOUT_ALLOWANCE + PILOT_VALIDATION_ROLLOUTS + DEV_COUNT
INFERENCE = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 12,
}
TRAIN_OPTIONS = {
    **INFERENCE, "algorithm": "gspo", "num_steps": PILOT_STEPS,
    "batch_size": BATCH_SIZE, "group_size": GROUP_SIZE,
    "max_concurrent_trajectories": MAX_CONCURRENT,
    "learning_rate": 1e-5, "lr_warmup_steps": 1,
    "lr_hold_steps": 4, "lr_min_ratio": 0.1,
    "val_interval_steps": 5, "val_num_tasks": EXPLORATORY_COUNT,
    "val_reasoning_effort": INFERENCE["reasoning_effort"],
    "val_temperature": INFERENCE["temperature"],
    "val_top_p": INFERENCE["top_p"],
    "val_max_output_tokens_per_turn": INFERENCE["max_output_tokens_per_turn"],
    "val_max_output_tokens_per_trajectory": INFERENCE["max_output_tokens_per_trajectory"],
    "val_max_turns_per_trajectory": INFERENCE["max_turns_per_trajectory"],
    "val_trajectory_timeout_seconds": INFERENCE["trajectory_timeout_seconds"],
    "load_weights_only": True,
}


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


def key(digest: str, operation: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG}/{TRAIN_SPEC_NAME}/{digest}/"
                                    f"{SOURCE_CHECKPOINT_ID}/{operation}"))


def staged_digest() -> str:
    verify_pilot_source()
    with tempfile.TemporaryDirectory(prefix="pool-probe-v2-train-plan-") as directory:
        root = stage_runtime(directory)
        digest = runtime_digest(root)
        sample = _BenchmarkPackage(
            build_spec(purpose="train").model_copy(
                update={"tasks": [task_spec(0, "train")]}),
            root)
        files = [item.path for item in sample.files()]
        if any(path.endswith(".pyc") or "__pycache__" in path for path in files) or \
                ".dockerignore" not in files:
            raise RuntimeError("Staged upload includes generated Python bytecode")
        return digest


def plan() -> dict:
    training_spec = build_spec(purpose="train")
    evaluation_spec = build_spec(purpose="eval")
    scenarios = {split: [load_pilot_state(i, split)["scenario"]
                         for i in range(15)] for split in ("train", "test")}
    if any(len(set(cases)) != 15 for cases in scenarios.values()):
        raise RuntimeError("Frozen pilot lacks one of each 15 scenarios per cycle")
    train_test_ids = {int(t.name[-6:]) for t in training_spec.tasks if t.split == "test"}
    eval_test_ids = {int(t.name[-6:]) for t in evaluation_spec.tasks if t.split == "test"}
    if (len(training_spec.tasks) != TRAIN_COUNT + EXPLORATORY_COUNT or
            len({task.name for task in training_spec.tasks}) != len(training_spec.tasks) or
            len(evaluation_spec.tasks) != TRAIN_COUNT + DEV_COUNT or
            len({task.name for task in evaluation_spec.tasks}) != len(evaluation_spec.tasks) or
            train_test_ids != set(range(EXPLORATORY_COUNT)) or
            eval_test_ids != set(range(DEV_COUNT))):
        raise RuntimeError("Two-probe manifests have wrong identity or split")
    exploratory = [load_pilot_state(i, "test") for i in range(EXPLORATORY_COUNT)]
    independent = [load_pilot_state(i, "test") for i in range(EXPLORATORY_COUNT, DEV_COUNT)]
    source_ids = pilot_selection()["test"]
    if (len(set(source_ids)) != DEV_COUNT or
            len({s["state_sha256"] for s in exploratory + independent}) != DEV_COUNT or
            any([s["scenario"] for s in independent[i:i+15]] != scenarios["test"]
                for i in range(0, INDEPENDENT_COUNT, 15))):
        raise RuntimeError("Exploratory and independent test states overlap or drifted")
    return {"spec_names": {"train": TRAIN_SPEC_NAME, "eval": EVAL_SPEC_NAME},
            "protocol_id": PROTOCOL_ID,
            "runtime_digest": staged_digest(),
            "train_states": TRAIN_COUNT, "exploratory_dev_states": EXPLORATORY_COUNT,
            "independent_dev_states": INDEPENDENT_COUNT,
            "calibration_test_ids": [0, EXPLORATORY_COUNT - 1],
            "independent_test_ids": [EXPLORATORY_COUNT, DEV_COUNT - 1],
            "calibration_source_ids": source_ids[:EXPLORATORY_COUNT],
            "pilot_steps": PILOT_STEPS, "planned_rollouts_including_validation":
                FUTURE_ROLLOUTS,
            "nominal_training_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "training_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
            "prior_v11_first_six_sample_windows_generated":
                PRIOR_FIRST_SIX_SAMPLE_WINDOWS_GENERATED,
            "pilot_validation_rollout_allowance": PILOT_VALIDATION_ROLLOUTS,
            "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
            "frozen_deployment_id": STEP49_DEPLOYMENT_ID,
            "source_scenarios": scenarios,
            "inference": INFERENCE, "train_options": TRAIN_OPTIONS,
            "no_cloud_resource_created": True}


def ensure_state(digest: str) -> dict:
    saved = state()
    if saved and saved.get("runtime_digest") != digest:
        raise RuntimeError("Saved pilot belongs to a different staged runtime")
    saved.setdefault("runtime_digest", digest)
    return saved


def _diagnostic_label(split: str, task_id: int) -> str:
    return f"{split}-{task_id}"


def require_diagnostics(client: Client, saved: dict) -> None:
    records = saved.get("diagnostics", {})
    if set(records) != {_diagnostic_label(*case) for case in DIAGNOSTICS}:
        raise RuntimeError("Four native two-probe diagnostics are required")
    for split, task_id in DIAGNOSTICS:
        record = records[_diagnostic_label(split, task_id)]
        did = record.get("id")
        if not did or client.diagnostics.get_status(did).status != "completed":
            raise RuntimeError(f"Diagnostic {split}/{task_id} is incomplete")
        report = client.diagnostics.get_diagnostics(did)
        if (report.failure or report.base_model_slug != MODEL or
                len(report.tasks or []) != 1):
            raise RuntimeError("Diagnostic has no clean Qwen task")
        result = report.tasks[0]
        if (result.status != "completed" or result.termination_reason != "ENV_DONE" or
                result.reward is None or result.failure or not result.trajectory_id):
            raise RuntimeError("Diagnostic lacks a native completed grade")
        actor = client.trajectories.retrieve(result.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        explanation = json.loads(actor.reward_components[0].explanation)
        frozen = client.trajectories.retrieve(explanation["frozen_trajectory_id"])
        audit_case(result, actor, frozen,
                   state=load_pilot_state(task_id, split),
                   task_id=task_id, split=split)


def verify_spec(client: Client, bench_id: str, *, purpose: str) -> str:
    if purpose not in ("train", "eval"):
        raise ValueError("Unknown spec purpose")
    test_count = EXPLORATORY_COUNT if purpose == "train" else DEV_COUNT
    spec_name = TRAIN_SPEC_NAME if purpose == "train" else EVAL_SPEC_NAME
    spec = client.specs.retrieve(bench_id)
    if spec.name != spec_name:
        raise RuntimeError("Uploaded spec has the wrong name")
    expected = {(split, index) for split, count in
                (("train", TRAIN_COUNT), ("test", test_count))
                for index in range(count)}
    seen = set()
    runtimes = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        label = item.label or ""
        try:
            prefix, split, numeric = label.rsplit("-", 2)
            index = int(numeric)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"Malformed task label {label!r}") from exc
        if prefix != "probe-train-v1" or (split, index) not in expected or \
                (split, index) in seen or item.split != split or \
                item.run_command != task_spec(index, split).run_command or \
                not item.runtime_id or not item.env_vars or \
                getattr(item.env_vars.get(SECRET_NAME), "secret_ref", None) != SECRET_NAME:
            raise RuntimeError(f"Uploaded task differs from frozen manifest: {label}")
        seen.add((split, index))
        runtimes.add(item.runtime_id)
    if seen != expected or len(tasks) != len(expected) or len(runtimes) != 1:
        raise RuntimeError("Uploaded spec lacks its exact identities on one runtime")
    runtime_id = next(iter(runtimes))
    matching = [row for row in client.specs.runtimes.list(bench_id)
                if row.runtime_id == runtime_id]
    if len(matching) != 1 or not matching[0].content_hash:
        raise RuntimeError("Uploaded runtime lacks its cloud content hash")
    return matching[0].content_hash


def require_spec(client: Client, saved: dict, *, purpose: str) -> str:
    bench_id = saved.get(f"{purpose}_bench_id")
    if not bench_id or not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Upload this exact two-probe {purpose} spec first")
    remote_hash = verify_spec(client, bench_id, purpose=purpose)
    if not saved.get(f"{purpose}_cloud_runtime_content_hash") or \
            remote_hash != saved[f"{purpose}_cloud_runtime_content_hash"]:
        raise RuntimeError("Uploaded runtime differs from pinned cloud content hash")
    if purpose == "eval" and saved.get("train_cloud_runtime_content_hash") != remote_hash:
        raise RuntimeError("Pilot and held-out evaluation runtimes differ")
    return bench_id


def audit_eval(client: Client, bench_id: str, run_id: str,
               *, checkpoint_id: str, training_id: str) -> dict:
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.status != "completed" or run.agent_id != project_id(client) or
            run.bench_id != bench_id or
            run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.training_run_id != training_id or
            run.deployment_id is not None or
            run.total_rollouts != DEV_COUNT or
            selection is None or selection.split != "test" or
            selection.selected_task_count != DEV_COUNT or
            selection.available_task_count != DEV_COUNT or
            progress.total_rollouts != DEV_COUNT or
            progress.terminal_rollouts != DEV_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != DEV_COUNT or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Pilot eval lacks 75 clean native development grades")
    if (run.options is None or run.options.val_num_tasks != DEV_COUNT or
            any(getattr(run.options, name, None) != value
                for name, value in INFERENCE.items())):
        raise RuntimeError("Pilot eval changed the playable two-probe settings")
    mapping = {}
    for item in client.specs.tasks.list(bench_id, split="test"):
        expected = task_spec(int((item.label or "")[-6:]), "test")
        if item.label != expected.name or item.run_command != expected.run_command:
            raise RuntimeError("Development task identity differs")
        mapping[item.task_id] = int(item.label[-6:])
    rows = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if (len(rows) != DEV_COUNT or len({row.task_id for row in rows}) != DEV_COUNT or
            {row.task_id for row in rows} != set(mapping) or
            len({row.trajectory_id for row in rows}) != DEV_COUNT):
        raise RuntimeError("Native development reward rows are missing or repeated")
    audited = []
    for row in rows:
        actor = client.trajectories.retrieve(row.trajectory_id, include_steps=True,
                                              include_reward_components=True)
        explanation = json.loads(actor.reward_components[0].explanation)
        frozen = client.trajectories.retrieve(explanation["frozen_trajectory_id"])
        task_id = mapping[row.task_id]
        audited.append(audit_case(row, actor, frozen,
                                  state=load_pilot_state(task_id, "test"),
                                  task_id=task_id, split="test"))
    reward_mean = sum(row["reward"] for row in audited) / DEV_COUNT
    if run.reward_mean is None or abs(run.reward_mean - reward_mean) > 1e-5:
        raise RuntimeError("Run reward mean differs from native game grades")
    ordered = sorted(audited, key=lambda row: row["task_id"])
    if [row["task_id"] for row in ordered] != list(range(DEV_COUNT)):
        raise RuntimeError("Native game rows do not cover exact test IDs 0-74")
    def cohort(start: int, end: int) -> dict:
        rows = ordered[start:end]
        return {"task_ids": [start, end - 1], "native_games": len(rows),
                "reward_mean": round(sum(r["reward"] for r in rows) / len(rows), 6),
                "valid_final_shots": sum(r["final_valid"] for r in rows),
                "frozen_calls": sum(r["frozen_calls"] for r in rows)}
    return {"run_id": run_id, "checkpoint_id": checkpoint_id,
            "training_run_id": training_id, "native_games": DEV_COUNT,
            "reward_mean": round(reward_mean, 6),
            "valid_final_shots": sum(row["final_valid"] for row in audited),
            "frozen_calls": sum(row["frozen_calls"] for row in audited),
            "exploratory_first15": cohort(0, EXPLORATORY_COUNT),
            "independent_ids15_74": cohort(EXPLORATORY_COUNT, DEV_COUNT),
            "rows": ordered}


def paired_checkpoint_gate(baseline: dict, candidate: dict) -> dict:
    """Predeclared decision-level go/no-go on the 60 untouched test IDs."""
    base_rows = baseline["rows"][EXPLORATORY_COUNT:DEV_COUNT]
    next_rows = candidate["rows"][EXPLORATORY_COUNT:DEV_COUNT]
    if (len(base_rows) != INDEPENDENT_COUNT or len(next_rows) != INDEPENDENT_COUNT or
            any((a["task_id"], a["state_sha256"], a["scenario"]) !=
                (b["task_id"], b["state_sha256"], b["scenario"])
                for a, b in zip(base_rows, next_rows)) or
            {row["task_id"] for row in base_rows} !=
                set(range(EXPLORATORY_COUNT, DEV_COUNT))):
        raise RuntimeError("Independent checkpoint comparison lacks paired states")
    differences = [b["reward"] - a["reward"]
                   for a, b in zip(base_rows, next_rows)]
    delta = sum(differences) / INDEPENDENT_COUNT
    rng = random.Random(20261126)
    bootstrap = sorted(sum(rng.choice(differences) for _ in differences) /
                       INDEPENDENT_COUNT for _ in range(20_000))
    ci = [bootstrap[499], bootstrap[19499]]
    base_invalid = sum(not row["final_valid"] for row in base_rows)
    next_invalid = sum(not row["final_valid"] for row in next_rows)
    criteria = {
        "mean_reward_gain_at_least_0_03": delta >= 0.03,
        "paired_bootstrap_95_lower_above_zero": ci[0] > 0,
        "invalid_final_shots_no_regression": next_invalid <= base_invalid,
    }
    return {"independent_task_ids": [EXPLORATORY_COUNT, DEV_COUNT - 1],
            "games_per_checkpoint": INDEPENDENT_COUNT,
            "baseline_mean": round(sum(row["reward"] for row in base_rows) /
                                   INDEPENDENT_COUNT, 6),
            "candidate_mean": round(sum(row["reward"] for row in next_rows) /
                                    INDEPENDENT_COUNT, 6),
            "paired_mean_gain": round(delta, 6),
            "paired_bootstrap_95_interval": [round(value, 6) for value in ci],
            "baseline_invalid_final": base_invalid,
            "candidate_invalid_final": next_invalid,
            "passed": all(criteria.values()), "criteria": criteria,
            "scope": "decision-level pilot gate only; full-game two-probe gates still required"}


def audit_pilot_training(client: Client, bench_id: str, run_id: str,
                         *, project: str) -> dict:
    """Read all native rollout grades, with exact attempted and group counts."""
    run = client.rl.runs.retrieve(run_id)
    progress = client.rl.runs.progress(run_id)
    if (run.status != "succeeded" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            progress.status != "succeeded" or
            progress.completed_steps != PILOT_STEPS or
            progress.total_steps != PILOT_STEPS or run.options is None or
            any(getattr(run.options, name, None) != value
                for name, value in TRAIN_OPTIONS.items())):
        raise RuntimeError("Pilot lacks exact five-step native training identity")
    task_ids = {}
    for item in client.specs.tasks.list(bench_id, split="train"):
        index = int((item.label or "")[-6:])
        expected = task_spec(index, "train")
        if (item.label != expected.name or
                item.run_command != expected.run_command or
                not item.task_id or item.task_id in task_ids):
            raise RuntimeError("Pilot train task differs from frozen selection")
        task_ids[item.task_id] = index
    if len(task_ids) != TRAIN_COUNT or set(task_ids.values()) != set(range(TRAIN_COUNT)):
        raise RuntimeError("Pilot train identity map is incomplete")
    summaries = list(client.rl.runs.list_step_summaries(run_id))
    metrics = list(client.rl.runs.list_step_metrics(run_id))
    if ([row.step for row in metrics] != list(range(1, PILOT_STEPS + 1)) or
            [row.step for row in summaries] != list(range(PILOT_STEPS))):
        raise RuntimeError("Pilot step metrics or native rollout summaries are incomplete")
    heldout = list(client.rl.rewards.list_held_out_rewards(run_id))
    if ([row.step for row in heldout] != [0, PILOT_STEPS] or
            any(row.round_completed is not True or
                row.expected_samples != EXPLORATORY_COUNT or
                row.completed_samples != EXPLORATORY_COUNT or
                row.loaded_trajectories != EXPLORATORY_COUNT or
                row.failed_samples != 0 or row.cancelled_samples != 0
                for row in heldout)):
        raise RuntimeError("Pilot validation did not complete exact 15-state rounds")
    seen_trajectories = set()
    step_rows = []
    for summary in summaries:
        count = summary.trajectory_count
        if (count < 0 or summary.completed_count != count or
                summary.termination_reasons != {"ENV_DONE": count} or
                summary.error_count != 0 or summary.incomplete_count != 0 or
                summary.correct_count + summary.partial_count +
                summary.incorrect_count != count or
                summary.completed_groups > summary.group_count or
                summary.no_signal_groups > summary.completed_groups):
            raise RuntimeError(f"Pilot step {summary.step} has non-native or failed rollouts")
        rewards = list(client.rl.rewards.list_trajectory_rewards(run_id, summary.step))
        if len(rewards) != count:
            raise RuntimeError(f"Pilot step {summary.step} reward rows differ from attempted")
        values = []
        for reward in rewards:
            if (not reward.trajectory_id or reward.trajectory_id in seen_trajectories or
                    not math.isfinite(reward.reward) or not 0 <= reward.reward <= 1):
                raise RuntimeError("Pilot reward row is duplicate or malformed")
            seen_trajectories.add(reward.trajectory_id)
            actor = client.trajectories.retrieve(reward.trajectory_id,
                                                  include_steps=True,
                                                  include_reward_components=True)
            if actor.task_id not in task_ids:
                raise RuntimeError("Pilot trajectory belongs to another task")
            explanation = json.loads(actor.reward_components[0].explanation)
            frozen = client.trajectories.retrieve(explanation["frozen_trajectory_id"])
            task_id = task_ids[actor.task_id]
            item = type("NativeItem", (), {
                "trajectory_id": reward.trajectory_id,
                "task_id": actor.task_id,
                "reward": reward.reward,
            })()
            audit_case(item, actor, frozen,
                       state=load_pilot_state(task_id, "train"),
                       task_id=task_id, split="train")
            values.append(reward.reward)
        step_rows.append({
            "step": summary.step,
            "attempted": count, "native_env_done": len(values),
            "reward_mean": round(sum(values) / len(values), 6) if values else None,
            "distinct_rewards": len(set(values)),
            "group_size": GROUP_SIZE,
            "groups": summary.group_count,
            "completed_groups": summary.completed_groups,
            "flat_groups": summary.no_signal_groups,
            "used_nonflat_groups": summary.used_groups,
            "discarded_nonflat_groups": summary.discarded_groups,
            "pending_nonflat_groups": summary.pending_groups,
            "termination_reasons": summary.termination_reasons,
        })
    optimizer_samples = step_rows[:PILOT_STEPS]
    used = sum(row["used_nonflat_groups"] for row in optimizer_samples)
    groups = sum(row["completed_groups"] for row in optimizer_samples)
    # Step summaries describe rollout sampling windows, not individual optimizer
    # batches. A successful two-step reference run used eight groups from window
    # zero and none from the final spillover window, while both optimizer metrics
    # completed. Requiring used_groups > 0 in every window would reject real
    # updates without evidence that an optimizer batch lacked signal.
    signal = {
        "at_least_two_used_groups_per_update_on_average": used >=
            BATCH_SIZE * PILOT_STEPS,
        "at_least_three_sampling_windows_with_used_groups": sum(
            row["used_nonflat_groups"] > 0 for row in optimizer_samples) >= 3,
        "at_least_20_percent_groups_used": groups > 0 and used / groups >= 0.2,
    }
    return {
        "training_run_id": run_id, "steps_completed": PILOT_STEPS,
        "nominal_rollouts": NOMINAL_TRAIN_ROLLOUTS,
        "attempted_rollouts": sum(row["attempted"] for row in step_rows),
        "native_env_done_rollouts": sum(row["native_env_done"] for row in step_rows),
        "validation_rounds": [{"step": row.step,
                               "native_games": row.loaded_trajectories,
                               "reward_mean": row.held_out_reward} for row in heldout],
        "group_signal": {"used_nonflat_groups": used,
                         "completed_groups": groups,
                         "flat_groups": sum(row["flat_groups"] for row in optimizer_samples),
                         "used_fraction": round(used / groups, 4) if groups else 0.0,
                         "passed": all(signal.values()), "criteria": signal},
        "step_rows": step_rows,
    }


def calibration_report(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise RuntimeError("A completed audited r8 calibration report is required")
    raw = path.read_bytes()
    result = json.loads(raw)
    summary = result.get("summary", {})
    if (result.get("version") != "decision-probe-v2-managed-calibration-report" or
            result.get("protocol_id") != PROTOCOL_ID or
            result.get("run_id") != R8_RUN_ID or
            result.get("checkpoint_id") != SOURCE_CHECKPOINT_ID or
            summary.get("completed_native_env_done_rollouts") != 120 or
            summary.get("actor_calls") != 360 or
            summary.get("deployment_token_usage_complete") is not True or
            summary.get("estimated_deployment_token_cost_usd") is None or
            not isinstance(summary.get("gate"), dict) or
            set(summary["gate"]) != {
                "all_native_graded", "all_final_actions_valid",
                "material_states_at_least_8_of_15",
                "mean_final_exceeds_first_probe"} or
            not all(summary["gate"].values())):
        raise RuntimeError("R8 two-probe calibration has not passed its native gate")
    return result, hashlib.sha256(raw).hexdigest()


def teacher_report(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise RuntimeError("The 200-game guarded-search comparison audit is required")
    raw = path.read_bytes()
    result = json.loads(raw)
    details = result.get("details", {})
    cohorts = details.get("cohorts", {})
    if (result.get("qwen_checkpoint_id") != SOURCE_CHECKPOINT_ID or
            not result.get("eval_id") or not result.get("bench_id") or
            not result.get("runtime_content_hash") or
            not result.get("runtime_sha256") or
            details.get("games") != 200 or details.get("racks") != 100 or
            set(cohorts) != {"post", "break"} or
            any(row.get("games") != 100 or row.get("racks") != 50
                for row in cohorts.values()) or
            not isinstance(details.get("teacher_gate", {}).get("passed"), bool)):
        raise RuntimeError("Guarded-search game comparison lacks its native audit")
    return result, hashlib.sha256(raw).hexdigest()


def cost_gate(client: Client, calibration_path: Path,
              teacher_path: Path = DEFAULT_TEACHER) -> dict:
    report, digest = calibration_report(calibration_path)
    teacher, teacher_digest = (teacher_report(teacher_path)
                               if teacher_path.is_file() else (None, None))
    historical = list(client.rl.runs.list_step_summaries(PRIOR_TRAINING_ID))
    first_six = {row.step: row for row in historical if 0 <= row.step <= 5}
    if (set(first_six) != set(range(6)) or
            sum(row.trajectory_count for row in first_six.values()) !=
            PRIOR_FIRST_SIX_SAMPLE_WINDOWS_GENERATED or
            any(row.completed_count != row.trajectory_count or
                row.termination_reasons != {"ENV_DONE": row.trajectory_count}
                for row in first_six.values())):
        raise RuntimeError("Historical v11 rollout allowance lacks native provenance")
    posted, by_run = posted_costs(client)
    calibration_usd = by_run.get(R8_RUN_ID)
    prior_train_usd = by_run.get(PRIOR_TRAINING_ID)
    if (calibration_usd is None or calibration_usd <= 0 or
            prior_train_usd is None or prior_train_usd <= 0):
        raise RuntimeError("Posted r8 calibration and prior training bills are required")
    token_estimate = float(report["summary"]["estimated_deployment_token_cost_usd"])
    if not math.isfinite(token_estimate) or token_estimate <= 0:
        raise RuntimeError("Calibration deployment token estimate is unavailable")
    # R8 grades two full games per task; v2 train grades only one. Reusing its
    # per-task charge is conservative. Price returned deployment tokens again
    # because separate deployment usage may not be in the managed run charge.
    rollout_allowance = (calibration_usd + token_estimate) * FUTURE_ROLLOUTS / 120
    optimizer_allowance = prior_train_usd * PILOT_STEPS / 11
    projected = COST_FACTOR * (rollout_allowance + optimizer_allowance)
    result = {"posted_organization_usd": round(posted, 2),
              "r8_calibration_run_id": R8_RUN_ID,
              "r8_calibration_report_sha256": digest,
              "teacher_comparison_report_sha256": teacher_digest,
              "teacher_comparison_eval_id": teacher["eval_id"] if teacher else None,
              "teacher_won_game_gate": (
                  teacher["details"]["teacher_gate"]["passed"] if teacher else None),
              "r8_posted_usd": round(calibration_usd, 4),
              "r8_deployment_token_estimate_usd": round(token_estimate, 4),
              "prior_training_posted_usd": round(prior_train_usd, 4),
              "future_rollout_allowance": FUTURE_ROLLOUTS,
              "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
              "historical_first_six_sample_windows_generated":
                  PRIOR_FIRST_SIX_SAMPLE_WINDOWS_GENERATED,
              "train_rollout_allowance_1_5x": TRAIN_ROLLOUT_ALLOWANCE,
              "pilot_validation_rollout_allowance": PILOT_VALIDATION_ROLLOUTS,
              "projected_future_usd_3x": round(projected, 2),
              "reserve_usd": RESERVE_USD,
              "credit_ceiling_usd": CEILING_USD,
              "unposted_costs_included": False,
              "passes": posted + projected + RESERVE_USD <= CEILING_USD}
    if not result["passes"]:
        raise RuntimeError(f"Two-probe pilot budget failed: {json.dumps(result)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "diagnose", "upload", "cost-gate",
                                            "baseline", "pilot", "pilot-report",
                                            "checkpoint-eval", "status", "report"))
    parser.add_argument("--calibration-report", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--teacher-report", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--checkpoint-id", help="Committed pilot checkpoint for evaluation")
    parser.add_argument("--which", choices=("baseline", "checkpoint"),
                        default="baseline", help="Native report selection")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    digest = staged_digest()
    saved = ensure_state(digest)
    client = checked_client()
    project = project_id(client)
    links = PlatformLinks.from_client(client)
    if args.command in ("diagnose", "upload", "baseline", "pilot", "checkpoint-eval"):
        verify_deployment(client, project)
        source_checkpoint(client, project)

    if args.command == "diagnose":
        gate = cost_gate(client, args.calibration_report, args.teacher_report)
        print("Budget", json.dumps(gate), flush=True)
        records = saved.setdefault("diagnostics", {})
        with tempfile.TemporaryDirectory(prefix="pool-probe-v2-train-diag-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != digest:
                raise RuntimeError("Runtime changed during diagnostic staging")
            for split, task_id in DIAGNOSTICS:
                label = _diagnostic_label(split, task_id)
                record = records.setdefault(label, {})
                if not record.get("id"):
                    if record.get("submitted"):
                        raise RuntimeError(f"Diagnostic {label} receipt is ambiguous")
                    record["submitted"] = True
                    save(saved)
                    receipt = start_task_diagnostic(
                        client, task_spec(task_id, split, with_runtime=True),
                        agent_id=project, root=root, base_model_slug=MODEL,
                        options={name: value for name, value in INFERENCE.items()
                                 if not name.startswith("val_")},
                    )
                    record["id"] = receipt.benchmark_diagnostic_id
                    save(saved)
                print("Diagnostic", label, record["id"], flush=True)
        return

    if args.command == "upload":
        require_diagnostics(client, saved)
        gate = cost_gate(client, args.calibration_report, args.teacher_report)
        print("Budget", json.dumps(gate), flush=True)
        with tempfile.TemporaryDirectory(prefix="pool-probe-v2-train-upload-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != digest:
                raise RuntimeError("Runtime changed during upload staging")
            for purpose in ("train", "eval"):
                bench_key = f"{purpose}_bench_id"
                operation_key = f"{purpose}_operation_id"
                hash_key = f"{purpose}_cloud_runtime_content_hash"
                if not saved.get(bench_key):
                    if saved.get(operation_key):
                        operation = get_operation(client, saved[operation_key])
                    else:
                        operation = start_push(
                            client, build_spec(purpose=purpose), agent_id=project,
                            root=root, build_images=True,
                            idempotency_key=key(digest, f"upload/{purpose}"))
                        saved[operation_key] = operation.id
                        save(saved)
                    result = operation.result(timeout=45 * 60)
                    saved[bench_key] = result.status.bench_id
                    save(saved)
                bench_id = saved[bench_key]
                if not client.specs.retrieve_readiness(bench_id).ready:
                    raise RuntimeError(f"Uploaded {purpose} runtime is not ready")
                cloud_hash = verify_spec(client, bench_id, purpose=purpose)
                if saved.get(hash_key) not in (None, cloud_hash):
                    raise RuntimeError("Uploaded cloud runtime content hash changed")
                saved[hash_key] = cloud_hash
                save(saved)
                print("Spec", purpose, bench_id, links.spec(project, bench_id))
            if saved["train_cloud_runtime_content_hash"] != \
                    saved["eval_cloud_runtime_content_hash"]:
                raise RuntimeError("Two-probe pilot and eval runtimes differ")
        return

    if args.command == "cost-gate":
        print(json.dumps(cost_gate(client, args.calibration_report,
                                   args.teacher_report), indent=2))
        return

    if args.command == "baseline":
        require_diagnostics(client, saved)
        bench_id = require_spec(client, saved, purpose="eval")
        gate = cost_gate(client, args.calibration_report, args.teacher_report)
        print("Budget", json.dumps(gate), flush=True)
        if not saved.get("baseline_eval_id"):
            receipt = client.evals.create(
                bench_id=bench_id, base_model_slug=MODEL,
                parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                task_split="test", options={**INFERENCE, "val_num_tasks": DEV_COUNT},
                display_name="Two-probe v2 step49 baseline, 75 native games",
                idempotency_key=key(digest, f"baseline/{bench_id}"))
            saved["baseline_eval_id"] = receipt.eval_run_id
            save(saved)
        print("Baseline", saved["baseline_eval_id"],
              links.evaluation(saved["baseline_eval_id"]))
        return

    if args.command == "pilot":
        require_diagnostics(client, saved)
        bench_id = require_spec(client, saved, purpose="train")
        eval_bench_id = require_spec(client, saved, purpose="eval")
        if not saved.get("baseline_eval_id"):
            raise RuntimeError("The 75-game same-spec step49 baseline is required")
        baseline = audit_eval(client, eval_bench_id, saved["baseline_eval_id"],
                              checkpoint_id=SOURCE_CHECKPOINT_ID,
                              training_id=SOURCE_TRAINING_ID)
        gate = cost_gate(client, args.calibration_report, args.teacher_report)
        print("Baseline", json.dumps({k: v for k, v in baseline.items() if k != "rows"}),
              "Budget", json.dumps(gate), flush=True)
        if not saved.get("pilot_training_id"):
            receipt = client.rl.train(
                bench_id=bench_id, base_model_slug=MODEL,
                parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                options=TRAIN_OPTIONS,
                display_name="Two-probe v2 five-step guarded pilot",
                idempotency_key=key(digest, f"pilot/{bench_id}"))
            saved["pilot_training_id"] = receipt.training_run_id
            saved["calibration_report_sha256"] = gate["r8_calibration_report_sha256"]
            save(saved)
        print("Pilot", saved["pilot_training_id"],
              links.training(saved["pilot_training_id"]))
        return

    if args.command == "pilot-report":
        bench_id = require_spec(client, saved, purpose="train")
        training_id = saved.get("pilot_training_id")
        if not training_id:
            raise RuntimeError("No five-step pilot has been submitted")
        print(json.dumps(audit_pilot_training(client, bench_id, training_id,
                                               project=project), indent=2))
        return

    if args.command == "checkpoint-eval":
        train_bench_id = require_spec(client, saved, purpose="train")
        bench_id = require_spec(client, saved, purpose="eval")
        training_id = saved.get("pilot_training_id")
        if not training_id or not args.checkpoint_id:
            raise RuntimeError("A pilot training ID and --checkpoint-id are required")
        checkpoint = verified_checkpoint(
            client, project=project, training_id=training_id,
            checkpoint_id=args.checkpoint_id,
            expected_bench_id=train_bench_id)
        if checkpoint.step_index != PILOT_STEPS:
            raise RuntimeError("Checkpoint is not the final five-step pilot weight")
        pilot = audit_pilot_training(client, train_bench_id, training_id,
                                     project=project)
        if not pilot["group_signal"]["passed"]:
            raise RuntimeError(f"Five-step pilot had insufficient group signal: "
                               f"{json.dumps(pilot['group_signal'])}")
        cost_gate(client, args.calibration_report, args.teacher_report)
        evals = saved.setdefault("checkpoint_evals", {})
        if args.checkpoint_id not in evals:
            receipt = client.evals.create(
                bench_id=bench_id, base_model_slug=MODEL,
                parent_checkpoint_id=args.checkpoint_id, task_split="test",
                options={**INFERENCE, "val_num_tasks": DEV_COUNT},
                display_name="Two-probe v2 pilot checkpoint, 75 native games",
                idempotency_key=key(digest, f"checkpoint/{bench_id}/{args.checkpoint_id}"))
            evals[args.checkpoint_id] = receipt.eval_run_id
            save(saved)
        print("Checkpoint eval", evals[args.checkpoint_id],
              links.evaluation(evals[args.checkpoint_id]))
        return

    if args.command == "status":
        for label, record in saved.get("diagnostics", {}).items():
            if did := record.get("id"):
                print("Diagnostic", label, did, client.diagnostics.get_status(did).status)
        for purpose in ("train", "eval"):
            if bench_id := saved.get(f"{purpose}_bench_id"):
                print("Spec", purpose, bench_id,
                      client.specs.retrieve_readiness(bench_id).ready,
                      links.spec(project, bench_id))
        for label, run_id in (("Baseline", saved.get("baseline_eval_id")),
                              ("Pilot", saved.get("pilot_training_id"))):
            if run_id:
                run = (client.evals.runs.retrieve(run_id) if label == "Baseline"
                       else client.rl.runs.retrieve(run_id))
                print(label, run_id, run.status)
        for checkpoint, run_id in saved.get("checkpoint_evals", {}).items():
            print("Checkpoint", checkpoint, run_id,
                  client.evals.runs.retrieve(run_id).status)
        return

    if args.command == "report":
        bench_id = require_spec(client, saved, purpose="eval")
        if args.which == "baseline":
            run_id = saved.get("baseline_eval_id")
            checkpoint_id, training_id = SOURCE_CHECKPOINT_ID, SOURCE_TRAINING_ID
        else:
            checkpoint_id = args.checkpoint_id
            training_id = saved.get("pilot_training_id")
            run_id = saved.get("checkpoint_evals", {}).get(checkpoint_id)
        if not run_id or not checkpoint_id or not training_id:
            raise RuntimeError("Requested native evaluation has not been submitted")
        current = audit_eval(client, bench_id, run_id,
                             checkpoint_id=checkpoint_id,
                             training_id=training_id)
        if args.which == "checkpoint":
            baseline_id = saved.get("baseline_eval_id")
            if not baseline_id:
                raise RuntimeError("Independent paired report needs its baseline")
            baseline = audit_eval(client, bench_id, baseline_id,
                                  checkpoint_id=SOURCE_CHECKPOINT_ID,
                                  training_id=SOURCE_TRAINING_ID)
            current["paired_independent_gate"] = paired_checkpoint_gate(
                baseline, current)
        print(json.dumps(current, indent=2))


if __name__ == "__main__":
    main()
