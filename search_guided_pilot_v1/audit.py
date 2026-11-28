"""Strict native full-game baseline, training, and checkpoint audits."""

from __future__ import annotations

import math
import random

from decision_v11_run import MODEL, SOURCE_CHECKPOINT_ID, SOURCE_TRAINING_ID
from search_guided_v1.calibration_audit import audit_case
from search_guided_v1.spec import (EXPLORATORY_TEST_COUNT, TEST_COUNT,
                                   TRAIN_COUNT, task_spec)


PILOT_STEPS = 5
BATCH_SIZE = 2
GROUP_SIZE = 4
NOMINAL_TRAIN_ROLLOUTS = PILOT_STEPS * BATCH_SIZE * GROUP_SIZE
INFERENCE = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 8,
}
EVAL_OPTIONS = {**INFERENCE, "val_num_tasks": TEST_COUNT}
SMOKE_TASKS = 5
SMOKE_OPTIONS = {**INFERENCE, "val_num_tasks": SMOKE_TASKS}
TRAIN_OPTIONS = {
    **INFERENCE, "algorithm": "gspo", "num_steps": PILOT_STEPS,
    "batch_size": BATCH_SIZE, "group_size": GROUP_SIZE,
    "max_concurrent_trajectories": 12,
    "learning_rate": 1e-5, "lr_warmup_steps": 1,
    "lr_hold_steps": 4, "lr_min_ratio": 0.1,
    "val_interval_steps": PILOT_STEPS,
    "val_num_tasks": EXPLORATORY_TEST_COUNT,
    "val_reasoning_effort": INFERENCE["reasoning_effort"],
    "val_temperature": INFERENCE["temperature"],
    "val_top_p": INFERENCE["top_p"],
    "val_max_output_tokens_per_turn": INFERENCE["max_output_tokens_per_turn"],
    "val_max_output_tokens_per_trajectory": INFERENCE["max_output_tokens_per_trajectory"],
    "val_max_turns_per_trajectory": INFERENCE["max_turns_per_trajectory"],
    "val_trajectory_timeout_seconds": INFERENCE["trajectory_timeout_seconds"],
    "load_weights_only": True,
}


def _task_map(client, bench_id: str, split: str, count: int) -> dict[str, int]:
    mapping = {}
    for item in client.specs.tasks.list(bench_id, split=split, limit=100):
        label = item.label or ""
        if not label.startswith(f"private-search24-v1-{split}-"):
            raise RuntimeError("Pilot task label differs from frozen manifest")
        try:
            task_id = int(label.rsplit("-", 1)[-1])
            expected = task_spec(task_id, split)
        except (ValueError, TypeError) as exc:
            raise RuntimeError("Pilot task ID is malformed") from exc
        if (task_id not in range(count) or item.run_command != expected.run_command or
                not item.task_id or item.task_id in mapping):
            raise RuntimeError("Pilot task differs from frozen manifest")
        mapping[item.task_id] = task_id
    if len(mapping) != count or set(mapping.values()) != set(range(count)):
        raise RuntimeError("Pilot task mapping is incomplete")
    return mapping


def audit_eval(client, *, project: str, bench_id: str, run_id: str,
               checkpoint_id: str, training_id: str) -> dict:
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.training_run_id != training_id or
            run.deployment_id is not None or run.total_rollouts != TEST_COUNT or
            selection is None or selection.split != "test" or
            selection.selected_task_count != TEST_COUNT or
            selection.available_task_count != TEST_COUNT or
            progress.total_rollouts != TEST_COUNT or
            progress.terminal_rollouts != TEST_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != TEST_COUNT or
            any(getattr(live, name, None) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Full-game eval lacks 75 exact native test grades")
    if run.options is None or any(getattr(run.options, name, None) != value
                                  for name, value in EVAL_OPTIONS.items()):
        raise RuntimeError("Full-game eval generation settings differ")
    mapping = _task_map(client, bench_id, "test", TEST_COUNT)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != TEST_COUNT or
            {row.task_id for row in rewards} != set(mapping) or
            len({row.task_id for row in rewards}) != TEST_COUNT or
            len({row.trajectory_id for row in rewards}) != TEST_COUNT):
        raise RuntimeError("Full-game eval has missing or duplicate native rewards")
    metadata = list(client.trajectories.list(eval_run_id=run_id, limit=100))
    if (len(metadata) != TEST_COUNT or
            {row.trajectory_id for row in metadata} !=
            {row.trajectory_id for row in rewards} or
            any(row.status != "completed" or row.termination_reason != "ENV_DONE"
                for row in metadata)):
        raise RuntimeError("Full-game eval has extra or failed trajectories")
    cases = []
    for row in rewards:
        actor = client.trajectories.retrieve(row.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        cases.append(audit_case(row, actor, state_id=mapping[row.task_id],
                                split="test"))
    cases.sort(key=lambda row: row["state_id"])
    avg = sum(row["reward"] for row in cases) / TEST_COUNT
    if run.reward_mean is None or not math.isfinite(run.reward_mean) or \
            abs(run.reward_mean - avg) > 1e-5:
        raise RuntimeError("Full-game eval native mean differs")
    def cohort(start: int, end: int) -> dict:
        rows = cases[start:end]
        return {"task_ids": [start, end - 1], "games": len(rows),
                "wins": sum(row["reward"] == 1 for row in rows),
                "invalid_forfeits": sum(row["invalid_actor"] for row in rows),
                "reward_mean": round(sum(row["reward"] for row in rows) / len(rows), 6)}
    return {"eval_id": run_id, "bench_id": bench_id,
            "checkpoint_id": checkpoint_id, "training_run_id": training_id,
            "native_games": TEST_COUNT, "reward_mean": round(avg, 6),
            "actor_wins": sum(row["reward"] == 1 for row in cases),
            "invalid_actor_forfeits": sum(row["invalid_actor"] for row in cases),
            "exploratory_0_14": cohort(0, EXPLORATORY_TEST_COUNT),
            "independent_15_74": cohort(EXPLORATORY_TEST_COUNT, TEST_COUNT),
            "cases": cases}


def audit_smoke(client, *, project: str, bench_id: str,
                run_id: str) -> dict:
    """Require five native games on the exact future baseline spec/runtime."""
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.training_run_id != SOURCE_TRAINING_ID or
            run.deployment_id is not None or run.total_rollouts != SMOKE_TASKS or
            selection is None or selection.split != "test" or
            selection.available_task_count != TEST_COUNT or
            selection.selected_task_count != SMOKE_TASKS or
            progress.total_rollouts != SMOKE_TASKS or
            progress.terminal_rollouts != SMOKE_TASKS or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != SMOKE_TASKS or
            any(getattr(live, name, None) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Same-spec smoke lacks five native completed games")
    if run.options is None or any(getattr(run.options, name, None) != value
                                  for name, value in SMOKE_OPTIONS.items()):
        raise RuntimeError("Same-spec smoke generation options differ")
    mapping = _task_map(client, bench_id, "test", TEST_COUNT)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if (len(rewards) != SMOKE_TASKS or
            any(row.task_id not in mapping for row in rewards) or
            len({row.task_id for row in rewards}) != SMOKE_TASKS or
            len({row.trajectory_id for row in rewards}) != SMOKE_TASKS):
        raise RuntimeError("Same-spec smoke has missing or duplicate native rewards")
    metadata = list(client.trajectories.list(eval_run_id=run_id))
    if (len(metadata) != SMOKE_TASKS or
            {row.trajectory_id for row in metadata} !=
            {row.trajectory_id for row in rewards} or
            any(row.status != "completed" or row.termination_reason != "ENV_DONE"
                for row in metadata)):
        raise RuntimeError("Same-spec smoke has extra or failed trajectories")
    cases = []
    for row in rewards:
        actor = client.trajectories.retrieve(row.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        cases.append(audit_case(row, actor, state_id=mapping[row.task_id],
                                split="test"))
    if any(row["actor_calls"] < 1 or row["shots"] < 1 or
           row["invalid_actor"] for row in cases):
        raise RuntimeError("Same-spec smoke did not play five valid guarded games")
    average = sum(row["reward"] for row in cases) / SMOKE_TASKS
    if run.reward_mean is None or abs(run.reward_mean - average) > 1e-5:
        raise RuntimeError("Same-spec smoke native mean differs")
    return {"eval_id": run_id, "bench_id": bench_id,
            "native_env_done_games": SMOKE_TASKS,
            "test_ids": sorted(row["state_id"] for row in cases),
            "reward_mean": round(average, 6),
            "actor_calls": sum(row["actor_calls"] for row in cases),
            "shots": sum(row["shots"] for row in cases),
            "cases": sorted(cases, key=lambda row: row["state_id"])}


def audit_training(client, *, project: str, bench_id: str,
                   run_id: str) -> dict:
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
        raise RuntimeError("Pilot is not the exact completed five-step search24 training run")
    mapping = _task_map(client, bench_id, "train", TRAIN_COUNT)
    summaries = list(client.rl.runs.list_step_summaries(run_id))
    metrics = list(client.rl.runs.list_step_metrics(run_id))
    if ([row.step for row in summaries] != list(range(PILOT_STEPS)) or
            [row.step for row in metrics] != list(range(1, PILOT_STEPS + 1))):
        raise RuntimeError("Pilot native sampling and optimizer steps are incomplete")
    heldout = list(client.rl.rewards.list_held_out_rewards(run_id))
    if ([row.step for row in heldout] != [0, PILOT_STEPS] or
            any(row.round_completed is not True or
                row.expected_samples != EXPLORATORY_TEST_COUNT or
                row.completed_samples != EXPLORATORY_TEST_COUNT or
                row.loaded_trajectories != EXPLORATORY_TEST_COUNT or
                row.failed_samples != 0 or row.cancelled_samples != 0
                for row in heldout)):
        raise RuntimeError("Pilot validation lacks both 15-game native rounds")
    seen = set()
    step_rows = []
    for summary in summaries:
        count = summary.trajectory_count
        if (count < 0 or summary.completed_count != count or
                summary.termination_reasons != {"ENV_DONE": count} or
                summary.error_count != 0 or summary.incomplete_count != 0 or
                summary.correct_count + summary.partial_count +
                summary.incorrect_count != count or
                summary.completed_groups > summary.group_count or
                summary.no_signal_groups > summary.completed_groups or
                summary.used_groups > summary.completed_groups):
            raise RuntimeError(f"Pilot sampling step {summary.step} has ungraded attempts")
        rewards = list(client.rl.rewards.list_trajectory_rewards(run_id, summary.step))
        if len(rewards) != count:
            raise RuntimeError("Pilot native rewards differ from attempted rollouts")
        native = []
        for reward in rewards:
            if (not reward.trajectory_id or reward.trajectory_id in seen or
                    type(reward.reward) not in (int, float) or
                    reward.reward not in (0.0, 1.0)):
                raise RuntimeError("Pilot has duplicate or nonbinary native grade")
            seen.add(reward.trajectory_id)
            actor = client.trajectories.retrieve(reward.trajectory_id,
                                                  include_steps=True,
                                                  include_reward_components=True)
            if actor.task_id not in mapping:
                raise RuntimeError("Pilot trajectory task is outside frozen training IDs")
            item = type("NativeItem", (), {
                "trajectory_id": reward.trajectory_id,
                "task_id": actor.task_id, "reward": reward.reward})()
            native.append(audit_case(item, actor, state_id=mapping[actor.task_id],
                                     split="train"))
        step_rows.append({
            "step": summary.step, "attempted": count,
            "native_env_done": len(native),
            "wins": sum(row["reward"] == 1 for row in native),
            "invalid_actor_forfeits": sum(row["invalid_actor"] for row in native),
            "distinct_rewards": len({row["reward"] for row in native}),
            "groups": summary.group_count,
            "completed_groups": summary.completed_groups,
            "flat_groups": summary.no_signal_groups,
            "used_nonflat_groups": summary.used_groups,
            "discarded_nonflat_groups": summary.discarded_groups,
            "pending_nonflat_groups": summary.pending_groups,
            "termination_reasons": summary.termination_reasons,
        })
    metadata = list(client.trajectories.list(training_run_id=run_id, limit=100))
    if (len(metadata) != len(seen) or
            {row.trajectory_id for row in metadata} != seen or
            any(row.status != "completed" or row.termination_reason != "ENV_DONE"
                for row in metadata)):
        raise RuntimeError("Pilot has extra, failed, or missing training trajectories")
    used = sum(row["used_nonflat_groups"] for row in step_rows)
    completed = sum(row["completed_groups"] for row in step_rows)
    criteria = {
        "at_least_ten_used_nonflat_groups": used >= BATCH_SIZE * PILOT_STEPS,
        "at_least_three_sampling_windows_with_used_groups": sum(
            row["used_nonflat_groups"] > 0 for row in step_rows) >= 3,
        "at_least_20_percent_completed_groups_used":
            completed > 0 and used / completed >= 0.2,
    }
    return {"training_run_id": run_id, "steps_completed": PILOT_STEPS,
            "nominal_training_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "attempted_rollouts": sum(row["attempted"] for row in step_rows),
            "native_env_done_rollouts": sum(row["native_env_done"] for row in step_rows),
            "invalid_actor_forfeits": sum(row["invalid_actor_forfeits"] for row in step_rows),
            "validation_rounds": [{"step": row.step,
                                   "native_games": row.loaded_trajectories,
                                   "reward_mean": row.held_out_reward}
                                  for row in heldout],
            "group_signal": {"used_nonflat_groups": used,
                             "completed_groups": completed,
                             "used_fraction": round(used / completed, 6) if completed else 0.0,
                             "criteria": criteria, "passed": all(criteria.values())},
            "step_rows": step_rows}


def paired_checkpoint_gate(baseline: dict, candidate: dict) -> dict:
    base = baseline["cases"][EXPLORATORY_TEST_COUNT:]
    next_ = candidate["cases"][EXPLORATORY_TEST_COUNT:]
    if (len(base) != 60 or len(next_) != 60 or
            any((a["state_id"], a["state_sha256"], a["scenario"]) !=
                (b["state_id"], b["state_sha256"], b["scenario"])
                for a, b in zip(base, next_))):
        raise RuntimeError("Checkpoint comparison lacks paired independent states")
    differences = [b["reward"] - a["reward"] for a, b in zip(base, next_)]
    gain = sum(differences) / len(differences)
    rng = random.Random(20261126)
    bootstrap = sorted(sum(rng.choice(differences) for _ in differences) /
                       len(differences) for _ in range(20_000))
    lower, upper = bootstrap[499], bootstrap[19499]
    base_invalid = sum(row["invalid_actor"] for row in base)
    next_invalid = sum(row["invalid_actor"] for row in next_)
    criteria = {
        "at_least_five_percentage_point_gain": gain >= 0.05,
        "paired_95pct_bootstrap_lower_above_zero": lower > 0,
        "invalid_actor_forfeits_no_regression": next_invalid <= base_invalid,
    }
    return {"independent_task_ids": [EXPLORATORY_TEST_COUNT, TEST_COUNT - 1],
            "games_per_checkpoint": 60,
            "baseline_win_rate": round(sum(row["reward"] for row in base) / 60, 6),
            "candidate_win_rate": round(sum(row["reward"] for row in next_) / 60, 6),
            "paired_win_rate_gain": round(gain, 6),
            "paired_95pct_interval": [round(lower, 6), round(upper, 6)],
            "baseline_invalid": base_invalid, "candidate_invalid": next_invalid,
            "criteria": criteria, "passed": all(criteria.values()),
            "scope": "development screen only; fresh paired-rack full-game gate still required"}
