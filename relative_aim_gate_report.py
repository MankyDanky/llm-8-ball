"""Read-only native-grade audit of the paired relative-angle prompt gate.

Usage:
    uv run python relative_aim_gate_report.py evr_control evr_relative

Both runs must use the same checkpoint, model, inference settings, frozen
opponent, and 80 opening-seat pairs. The script makes no cloud changes.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from trajectory import Client

from league_v4.openings import TEST_OPENINGS, TEST_SEED_BASE, verify_openings
from league_v4_report import (
    GAME_COUNT, OPTION_NAMES, LeagueRun, _audit_reward, _equal, _summary,
    compare_runs,
)
from relative_aim_gate.spec import SPEC_NAMES
from relative_aim_gate_run import MODEL, OPTIONS, ORG, STEP49_CHECKPOINT_ID


TASK_COMMAND = re.compile(
    r"python -u -m relative_aim_gate\.harness --episode-id (\d+) "
    r"--variant (control|relative) --deployment-id (dpy_[A-Za-z0-9]+)"
)


def task_map(client: Client, bench_id: str, variant: str
             ) -> tuple[dict[str, tuple[int, int]], str, str]:
    """Verify all 80 tasks, labels, fixed opponent, and selected prompt."""
    if variant not in SPEC_NAMES:
        raise ValueError("Variant must be control or relative")
    expected_name = SPEC_NAMES[variant]
    spec = client.specs.retrieve(bench_id)
    if spec.name != expected_name:
        raise ValueError(f"{bench_id} is not the {expected_name} spec")
    tasks = list(client.specs.tasks.list(bench_id, split="test", limit=100))
    mapping: dict[str, tuple[int, int]] = {}
    seen: set[int] = set()
    opponents: set[str] = set()
    runtimes: set[str] = set()
    for task in tasks:
        match = TASK_COMMAND.fullmatch(task.run_command or "")
        if match is None:
            raise ValueError(f"Unexpected test command for {task.task_id}")
        episode_id, actual_variant, opponent_id = match.groups()
        episode_id = int(episode_id)
        if (episode_id not in range(GAME_COUNT) or episode_id in seen or
                actual_variant != variant or
                task.label != f"relative-aim-test-{episode_id:05d}" or
                task.split != "test" or not task.runtime_id or
                "POOL_MATCH_ORG_KEY" not in task.env_vars):
            raise ValueError(f"Unexpected or repeated test task {task.task_id}")
        seen.add(episode_id)
        mapping[task.task_id] = (TEST_SEED_BASE + episode_id // 2,
                                 episode_id % 2)
        opponents.add(opponent_id)
        runtimes.add(task.runtime_id)
    if seen != set(range(GAME_COUNT)) or len(mapping) != GAME_COUNT:
        raise ValueError(f"{bench_id} lacks the complete {GAME_COUNT} test games")
    if len(opponents) != 1 or len(runtimes) != 1:
        raise ValueError(f"{bench_id} mixes opponent or runtime configurations")
    return mapping, next(iter(opponents)), next(iter(runtimes))


def read_run(client: Client, run_id: str, variant: str,
             *, workers: int = 8, bootstrap_samples: int = 5000) -> LeagueRun:
    """Verify every native reward and opening, then summarize one run."""
    if workers < 1 or bootstrap_samples < 1:
        raise ValueError("workers and bootstrap samples must be positive")
    opening_hashes = {
        seed: row["state_sha256"] for seed, row in verify_openings().items()
        if row["split"] == "test"
    }
    if set(opening_hashes) != {TEST_SEED_BASE + i for i in range(TEST_OPENINGS)}:
        raise ValueError("Local opening hashes do not cover 40 held-out racks")
    run = client.evals.runs.retrieve(run_id)
    if run.status != "completed" or run.reward_mean is None:
        raise ValueError(f"{run_id} is not a completed, graded evaluation")
    if run.base_model_slug != MODEL or run.parent_checkpoint_id != STEP49_CHECKPOINT_ID:
        raise ValueError(f"{run_id} uses the wrong model or checkpoint")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != GAME_COUNT or
            selection.available_task_count != GAME_COUNT):
        raise ValueError(f"{run_id} did not select all {GAME_COUNT} league test games")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or progress.remaining_rollouts != 0 or
            progress.terminal_rollouts != GAME_COUNT or
            live is None or live.scored_rollouts != GAME_COUNT or
            live.failed_rollouts != 0 or live.cancelled_rollouts != 0 or
            live.running_rollouts != 0 or live.waiting_rollouts != 0 or
            live.awaiting_result_rollouts != 0):
        raise ValueError(f"{run_id} contains incomplete, failed, or cancelled rollouts")
    if run.options is None:
        raise ValueError(f"{run_id} has no inference options")
    for key, value in OPTIONS.items():
        if getattr(run.options, key, None) != value:
            raise ValueError(f"{run_id} changed inference option {key}")
    mapping, opponent_id, runtime_id = task_map(client, run.bench_id, variant)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if len(rewards) != GAME_COUNT:
        raise ValueError(f"{run_id} has {len(rewards)} native rewards, expected {GAME_COUNT}")
    seen_tasks: set[str] = set()
    seen_trajectories: set[str] = set()
    for item in rewards:
        if (item.task_id not in mapping or item.task_id in seen_tasks or
                item.trajectory_id in seen_trajectories):
            raise ValueError(f"{run_id} has an unexpected or duplicate native reward")
        seen_tasks.add(item.task_id)
        seen_trajectories.add(item.trajectory_id)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        audited = list(executor.map(
            lambda item: _audit_reward(client, item, mapping[item.task_id],
                                       opening_hashes[mapping[item.task_id][0]]),
            rewards,
        ))
    rows = {(row["rack_seed"], row["actor_seat"]): row for row in audited}
    if len(rows) != GAME_COUNT:
        raise ValueError(f"{run_id} has duplicate opening-seat explanations")
    empirical_mean = mean(row["native_reward"] for row in audited)
    _equal(run.reward_mean, empirical_mean, "run reward mean", (0, 0), tolerance=1e-5)
    if live.final_reward_mean is not None:
        _equal(live.final_reward_mean, empirical_mean, "final progress reward mean",
               (0, 0), tolerance=1e-5)
    options = tuple(getattr(run.options, name) for name in OPTION_NAMES)
    if any(type(row.get("relative_actor_shots")) is not int or
           not 0 <= row["relative_actor_shots"] <= row["actor_shots"]
           for row in audited):
        raise ValueError(f"{run_id} has invalid relative-shot counts")
    if variant == "control" and any(row["relative_actor_shots"] for row in audited):
        raise ValueError(f"{run_id} control used relative shots")
    summary = _summary(run_id, run, rows, "frozen", opponent_id,
                       runtime_id, bootstrap_samples)
    summary["relative_actor_shots"] = sum(row["relative_actor_shots"] for row in audited)
    return LeagueRun(
        run_id, run.bench_id, run.base_model_slug, options,
        "frozen", opponent_id, runtime_id, rows,
        summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_run_id", help="80-game guarded v8 control evaluation")
    parser.add_argument("candidate_run_id", help="80-game optional relative-angle evaluation")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    client = Client()
    if client.organizations.retrieve_current()["organization_key"] != ORG:
        raise ValueError(f"Expected organization {ORG}")
    control = read_run(client, args.control_run_id, "control",
                       workers=args.workers,
                       bootstrap_samples=args.bootstrap_samples)
    candidate = read_run(client, args.candidate_run_id, "relative",
                         workers=args.workers,
                         bootstrap_samples=args.bootstrap_samples)
    if control.runtime_id != candidate.runtime_id:
        raise ValueError("A/B specs did not resolve to one shared runtime")
    if control.opponent_id != candidate.opponent_id:
        raise ValueError("A/B specs use different frozen opponents")
    comparison = compare_runs(control, candidate,
                              bootstrap_samples=args.bootstrap_samples,
                              allow_prompt_ablation=True)
    print(json.dumps({"v8_control": control.summary,
                      "relative_candidate": candidate.summary,
                      "paired_comparison": comparison},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
