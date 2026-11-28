"""Read-only audit of the mixed-opponent league's 80 held-out games.

Usage:
    uv run python league_v8_report.py evr_baseline
    uv run python league_v8_report.py evr_baseline evr_candidate

The held-out opponent is the frozen step-49 deployment. All 40 openings are
played from both seats. A comparison resamples opening pairs, not individual
games, and requires the same spec, runtime, opponent, model, and inference
settings. No evaluation or reward is created by this script.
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
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT, SPEC_NAME
from league_v8_run import INFERENCE, MODEL, ORG


TASK_COMMAND = re.compile(
    r"python -u -m league_v8\.harness --episode-id (\d+) "
    r"--split test --opponent frozen --deployment-id (dpy_[A-Za-z0-9]+)"
)


def task_map(client: Client, bench_id: str, *,
             expected_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT
             ) -> tuple[dict[str, tuple[int, int]], str]:
    """Match every test task ID to its frozen opening and learner seat."""
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"{bench_id} is not the {SPEC_NAME} spec")
    tasks = list(client.specs.tasks.list(bench_id, split="test", limit=100))
    mapping: dict[str, tuple[int, int]] = {}
    seen_episodes: set[int] = set()
    runtimes: set[str] = set()
    for task in tasks:
        match = TASK_COMMAND.fullmatch(task.run_command or "")
        if match is None:
            raise ValueError(f"Unexpected test command for {task.task_id}")
        episode_id, deployment_id = int(match.group(1)), match.group(2)
        if (episode_id not in range(GAME_COUNT) or episode_id in seen_episodes or
                not isinstance(task.task_id, str) or not task.task_id or
                task.task_id in mapping or
                task.label != f"league-v8-test-{episode_id:05d}" or
                task.split != "test" or not task.runtime_id or
                not task.env_vars or "POOL_MATCH_ORG_KEY" not in task.env_vars or
                deployment_id != expected_deployment_id):
            raise ValueError(f"Unexpected or repeated test task {task.task_id}")
        mapping[task.task_id] = (TEST_SEED_BASE + episode_id // 2, episode_id % 2)
        seen_episodes.add(episode_id)
        runtimes.add(task.runtime_id)
    if seen_episodes != set(range(GAME_COUNT)) or len(mapping) != GAME_COUNT:
        raise ValueError(f"{bench_id} lacks the complete {GAME_COUNT} test games")
    if len(runtimes) != 1:
        raise ValueError(f"{bench_id} mixes test runtimes")
    return mapping, next(iter(runtimes))


def read_run(client: Client, run_id: str, *, workers: int = 8,
             bootstrap_samples: int = 5000,
             opening_hashes: dict[int, str] | None = None,
             expected_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT) -> LeagueRun:
    """Verify complete native grades, identities, and reward explanations."""
    if workers < 1 or bootstrap_samples < 1:
        raise ValueError("workers and bootstrap samples must be positive")
    if opening_hashes is None:
        opening_hashes = {
            seed: row["state_sha256"] for seed, row in verify_openings().items()
            if row["split"] == "test"
        }
    if set(opening_hashes) != {TEST_SEED_BASE + i for i in range(TEST_OPENINGS)}:
        raise ValueError("Local opening hashes do not cover exactly 40 held-out racks")
    run = client.evals.runs.retrieve(run_id)
    if run.status != "completed" or run.reward_mean is None:
        raise ValueError(f"{run_id} is not a completed, graded evaluation")
    if run.base_model_slug != MODEL:
        raise ValueError(f"{run_id} uses unexpected model {run.base_model_slug}")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != GAME_COUNT or
            selection.available_task_count != GAME_COUNT):
        raise ValueError(f"{run_id} did not select all {GAME_COUNT} league test games")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != GAME_COUNT or
            live.failed_rollouts != 0 or live.cancelled_rollouts != 0 or
            live.running_rollouts != 0 or live.waiting_rollouts != 0 or
            live.awaiting_result_rollouts != 0):
        raise ValueError(f"{run_id} contains incomplete, failed, or cancelled rollouts")
    if run.options is None:
        raise ValueError(f"{run_id} has no inference settings")
    for name, value in INFERENCE.items():
        if getattr(run.options, name, None) != value:
            raise ValueError(f"{run_id} changed inference setting {name}")
    options = tuple(getattr(run.options, name) for name in OPTION_NAMES)
    mapping, runtime_id = task_map(client, run.bench_id,
                                   expected_deployment_id=expected_deployment_id)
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
    summary = _summary(run_id, run, rows, "frozen", expected_deployment_id,
                       runtime_id, bootstrap_samples)
    # The v4-native explanation records called pockets and fouls separately.
    # A called ball can drop on a foul, so a legal-pot count is not recoverable.
    summary["called_pots_include_possible_fouls"] = True
    summary["legal_called_pots"] = "undetermined: per-shot foul flags are absent from native summary"
    return LeagueRun(run_id, run.bench_id, run.base_model_slug, options,
                     "frozen", expected_deployment_id, runtime_id, rows, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="One run, or baseline then candidate")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--expected-opponent-deployment", default=DEFAULT_STEP49_DEPLOYMENT)
    args = parser.parse_args()
    if len(args.run_ids) > 2:
        parser.error("provide one run or a baseline and candidate")
    if args.workers < 1 or args.bootstrap_samples < 1:
        parser.error("workers and bootstrap samples must be positive")
    client = Client()
    current_org = client.organizations.retrieve_current()["organization_key"]
    if current_org != ORG:
        raise ValueError(f"Expected Trajectory organization {ORG}; got {current_org}")
    runs = [read_run(client, run_id, workers=args.workers,
                     bootstrap_samples=args.bootstrap_samples,
                     expected_deployment_id=args.expected_opponent_deployment)
            for run_id in args.run_ids]
    result = {"runs": [run.summary for run in runs]}
    if len(runs) == 2:
        result["paired_comparison"] = compare_runs(runs[0], runs[1],
                                                   bootstrap_samples=args.bootstrap_samples)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
