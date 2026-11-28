"""Audit completed league_v4 evaluations and compare paired post-break games.

Usage:
    .venv/bin/python league_v4_report.py evr_...
    .venv/bin/python league_v4_report.py evr_step49 evr_step100

Only Trajectory read endpoints and the local frozen opening file are used. The
first run is the baseline in a comparison; the second is the candidate.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import mean
from typing import Any

from trajectory import Client

from league_v4.openings import TEST_OPENINGS, TEST_SEED_BASE, verify_openings
from league_v4.spec import SPEC_NAME


GAME_COUNT = TEST_OPENINGS * 2
MAX_SHOTS = 80
SHAPING_WEIGHT = 0.08
REWARD_COMPONENT = "league_v4_reward"
OUTCOME_COMPONENT = "league_v4_match_outcome"
TASK_COMMAND = re.compile(
    r"python -u /app/league_v4/harness\.py --episode-id (\d+) "
    r"--split test --opponent (physics|frozen) "
    r"(?:--search-simulations (\d+)|--deployment-id (dpy_[A-Za-z0-9]+))"
)
OPTION_NAMES = (
    "reasoning_effort", "temperature", "top_p", "top_k",
    "max_output_tokens_per_turn", "max_output_tokens_per_trajectory",
    "max_turns_per_trajectory", "trajectory_timeout_seconds",
)


@dataclass(frozen=True)
class LeagueRun:
    run_id: str
    bench_id: str
    model: str | None
    options: tuple[Any, ...]
    opponent: str
    opponent_id: str | None
    runtime_id: str
    rows: dict[tuple[int, int], dict]
    summary: dict


def _number(value: Any, name: str, identity: tuple[int, int]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{identity}: invalid {name}: {value!r}")
    return float(value)


def _count(value: Any, name: str, identity: tuple[int, int], upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= upper:
        raise ValueError(f"{identity}: invalid {name}: {value!r}")
    return value


def _equal(left: Any, right: Any, description: str, identity: tuple[int, int],
           tolerance: float = 1e-6) -> None:
    if abs(_number(left, description, identity) - _number(right, description, identity)) > tolerance:
        raise ValueError(f"{identity}: {description} mismatch: {left!r} versus {right!r}")


def _task_map(client: Client, bench_id: str, *, spec_name: str = SPEC_NAME,
              task_namespace: str = "league_v4") -> tuple[dict[str, tuple[int, int]], str, str | None, str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != spec_name:
        raise ValueError(f"{bench_id} is not the {spec_name} spec")
    task_command = re.compile(
        rf"python -u /app/{re.escape(task_namespace)}/harness\.py --episode-id (\d+) "
        r"--split test --opponent (physics|frozen) "
        r"(?:--search-simulations (\d+)|--deployment-id (dpy_[A-Za-z0-9]+))"
    )
    tasks = list(client.specs.tasks.list(bench_id, split="test", limit=100))
    expected = set(range(GAME_COUNT))
    seen: set[int] = set()
    mapping: dict[str, tuple[int, int]] = {}
    opponents: set[tuple[str, str | None]] = set()
    runtimes: set[str] = set()
    for task in tasks:
        match = task_command.fullmatch(task.run_command or "")
        if match is None:
            raise ValueError(f"Unexpected test command for {task.task_id}")
        episode_id = int(match.group(1))
        opponent = match.group(2)
        opponent_id = match.group(4) if opponent == "frozen" else None
        if (episode_id not in expected or episode_id in seen or
                task.label != f"{task_namespace.replace('_', '-')}-test-{episode_id:05d}" or
                task.split != "test" or not task.runtime_id):
            raise ValueError(f"Unexpected or repeated test task {task.task_id}")
        if opponent == "frozen" and (opponent_id is None or match.group(3) is not None or
                                     "POOL_MATCH_ORG_KEY" not in task.env_vars):
            raise ValueError(f"{task.task_id} lacks a valid frozen-opponent setup")
        if opponent == "physics" and (match.group(3) is None or int(match.group(3)) < 1):
            raise ValueError(f"{task.task_id} has invalid physics search settings")
        seen.add(episode_id)
        mapping[task.task_id] = (TEST_SEED_BASE + episode_id // 2, episode_id % 2)
        opponents.add((opponent, opponent_id))
        runtimes.add(task.runtime_id)
    if seen != expected or len(mapping) != GAME_COUNT:
        raise ValueError(f"{bench_id} lacks the complete {GAME_COUNT} test games")
    if len(opponents) != 1 or len(runtimes) != 1:
        raise ValueError(f"{bench_id} mixes opponent or runtime configurations")
    opponent, opponent_id = next(iter(opponents))
    return mapping, opponent, opponent_id, next(iter(runtimes))


def _audit_reward(client: Client, item: Any, identity: tuple[int, int],
                  opening_hash: str) -> dict:
    trajectory = client.trajectories.retrieve(item.trajectory_id,
                                              include_reward_components=True)
    if trajectory.termination_reason != "ENV_DONE" or trajectory.status != "completed":
        raise ValueError(f"{item.trajectory_id}: not a completed ENV_DONE trajectory")
    if trajectory.task_id is not None and trajectory.task_id != item.task_id:
        raise ValueError(f"{item.trajectory_id}: task ID differs from native reward")
    _equal(trajectory.reward, item.reward, "trajectory reward", identity)
    components = trajectory.reward_components or []
    rewards = [part for part in components if part.name == REWARD_COMPONENT]
    outcomes = [part for part in components if part.name == OUTCOME_COMPONENT]
    if len(rewards) != 1 or len(outcomes) != 1 or not rewards[0].explanation:
        raise ValueError(f"{item.trajectory_id}: missing or duplicate native league components")
    if rewards[0].weight != 1 or outcomes[0].weight != 0:
        raise ValueError(f"{item.trajectory_id}: unexpected component weights")
    _equal(rewards[0].value, item.reward, "native reward", identity)
    try:
        summary = json.loads(rewards[0].explanation)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{item.trajectory_id}: invalid league reward explanation") from exc
    if not isinstance(summary, dict):
        raise ValueError(f"{item.trajectory_id}: league explanation is not an object")
    seed, seat = identity
    episode_id = (seed - TEST_SEED_BASE) * 2 + seat
    if (type(summary.get("episode_id")) is not int or
            type(summary.get("rack_seed")) is not int or
            type(summary.get("actor_seat")) is not int or
            summary["episode_id"] != episode_id or summary.get("split") != "test" or
            summary["rack_seed"] != seed or summary["actor_seat"] != seat or
            summary.get("opening_sha256") != opening_hash or
            summary.get("termination_reason") != "ENV_DONE"):
        raise ValueError(f"{item.trajectory_id}: explanation identity or opening mismatch")
    winner = summary.get("winner")
    if winner is not None and (isinstance(winner, bool) or winner not in (0, 1)):
        raise ValueError(f"{identity}: invalid winner {winner!r}")
    expected_outcome = 0.5 if winner is None else float(winner == seat)
    _equal(summary.get("outcome"), expected_outcome, "outcome", identity)
    _equal(outcomes[0].value, expected_outcome, "native outcome component", identity)
    ending = summary.get("ending")
    if ending not in {"eight_ball", "invalid_actor_shot", "invalid_opponent_shot", "shot_limit"}:
        raise ValueError(f"{identity}: invalid ending {ending!r}")
    shots = _count(summary.get("shots"), "shots", identity, MAX_SHOTS)
    actor_shots = _count(summary.get("actor_shots"), "actor_shots", identity, MAX_SHOTS)
    opponent_shots = _count(summary.get("opponent_shots"), "opponent_shots", identity, MAX_SHOTS)
    if actor_shots + opponent_shots != shots:
        raise ValueError(f"{identity}: actor and opponent shot counts differ from total")
    for side, side_shots in (("actor", actor_shots), ("opponent", opponent_shots)):
        _count(summary.get(side + "_fouls"), side + "_fouls", identity, side_shots)
        _count(summary.get(side + "_called_pots"), side + "_called_pots", identity, side_shots)
    groups = summary.get("groups")
    if not (isinstance(groups, list) and
            groups in (["open", "open"], ["solids", "stripes"], ["stripes", "solids"])):
        raise ValueError(f"{identity}: invalid final group assignment {groups!r}")
    invalid_action = summary.get("invalid_action")
    if ending == "shot_limit":
        if winner is not None or shots != MAX_SHOTS or invalid_action is not None:
            raise ValueError(f"{identity}: inconsistent shot-limit ending")
    elif ending == "eight_ball":
        if winner is None or shots < 1 or invalid_action is not None:
            raise ValueError(f"{identity}: inconsistent 8-ball ending")
    elif (winner != (1 - seat if ending == "invalid_actor_shot" else seat) or
          not isinstance(invalid_action, str) or not invalid_action or shots >= MAX_SHOTS):
        raise ValueError(f"{identity}: inconsistent invalid-shot forfeit")
    quality = _number(summary.get("actor_shot_quality"), "actor_shot_quality", identity)
    if not 0 <= quality <= 1:
        raise ValueError(f"{identity}: actor shot quality outside [0, 1]")
    reward = (1 - SHAPING_WEIGHT) * expected_outcome + SHAPING_WEIGHT * quality
    _equal(summary.get("reward"), reward, "explanation reward formula", identity)
    _equal(item.reward, summary["reward"], "native versus explanation reward", identity)
    return {**summary, "task_id": item.task_id, "trajectory_id": item.trajectory_id,
            "native_reward": item.reward}


def _percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _rack_bootstrap(rack_values: list[float], samples: int) -> list[float]:
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = random.Random(20261125)
    distribution = sorted(mean(rng.choices(rack_values, k=len(rack_values)))
                          for _ in range(samples))
    return [round(_percentile(distribution, tail), 6) for tail in (0.025, 0.975)]


def _summary(run_id: str, run: Any, rows: dict[tuple[int, int], dict],
             opponent: str, opponent_id: str | None, runtime_id: str,
             bootstrap_samples: int) -> dict:
    values = list(rows.values())
    endings = Counter(row["ending"] for row in values)
    outcome_by_ending: dict[str, dict[str, int]] = {}
    for ending in ("eight_ball", "invalid_actor_shot", "invalid_opponent_shot", "shot_limit"):
        subset = [row for row in values if row["ending"] == ending]
        outcome_by_ending[ending] = {
            "wins": sum(row["outcome"] == 1 for row in subset),
            "draws": sum(row["outcome"] == 0.5 for row in subset),
            "losses": sum(row["outcome"] == 0 for row in subset),
        }
    rack_scores = [(rows[TEST_SEED_BASE + rack, 0]["outcome"] +
                    rows[TEST_SEED_BASE + rack, 1]["outcome"]) / 2
                   for rack in range(TEST_OPENINGS)]
    rack_wins = [(int(rows[TEST_SEED_BASE + rack, 0]["outcome"] == 1) +
                  int(rows[TEST_SEED_BASE + rack, 1]["outcome"] == 1)) / 2
                 for rack in range(TEST_OPENINGS)]
    group_counts = Counter(row["groups"][row["actor_seat"]] for row in values)
    outcomes_by_group = {
        group: {
            "wins": sum(row["outcome"] == 1 for row in values
                        if row["groups"][row["actor_seat"]] == group),
            "draws": sum(row["outcome"] == 0.5 for row in values
                         if row["groups"][row["actor_seat"]] == group),
            "losses": sum(row["outcome"] == 0 for row in values
                          if row["groups"][row["actor_seat"]] == group),
        } for group in ("open", "solids", "stripes")
    }
    return {
        "run_id": run_id, "bench_id": run.bench_id, "checkpoint_id": run.parent_checkpoint_id,
        "model": run.base_model_slug, "status": run.status, "games": len(values),
        "opponent": opponent, "opponent_deployment_id": opponent_id,
        "runtime_id": runtime_id, "native_reward_mean": round(run.reward_mean, 6),
        "mean_reward": round(mean(row["native_reward"] for row in values), 6),
        "wins": sum(row["outcome"] == 1 for row in values),
        "draws": sum(row["outcome"] == 0.5 for row in values),
        "losses": sum(row["outcome"] == 0 for row in values),
        "match_score": round(mean(row["outcome"] for row in values), 6),
        "win_rate": round(mean(row["outcome"] == 1 for row in values), 6),
        "rack_bootstrap_match_score_95_percent_interval": _rack_bootstrap(rack_scores, bootstrap_samples),
        "rack_bootstrap_win_rate_95_percent_interval": _rack_bootstrap(rack_wins, bootstrap_samples),
        "by_actor_seat": {
            str(seat): {
                "wins": sum(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 1
                            for rack in range(TEST_OPENINGS)),
                "draws": sum(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 0.5
                             for rack in range(TEST_OPENINGS)),
                "losses": sum(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 0
                              for rack in range(TEST_OPENINGS)),
            } for seat in (0, 1)
        },
        "endings": dict(endings), "outcomes_by_ending": outcome_by_ending,
        "eight_ball_legality": "undetermined: the native summary omits terminal-shot foul flags",
        "eight_ball_legal_or_foul_undetermined": endings["eight_ball"],
        "actor_groups": dict(group_counts), "outcomes_by_actor_group": outcomes_by_group,
        "open_group_finishes": group_counts["open"],
        "shot_counts": {
            "total": sum(row["shots"] for row in values),
            "mean_per_game": round(mean(row["shots"] for row in values), 3),
            "max_per_game": max(row["shots"] for row in values),
            "actor": sum(row["actor_shots"] for row in values),
            "opponent": sum(row["opponent_shots"] for row in values),
        },
        "fouls": {side: sum(row[side + "_fouls"] for row in values)
                  for side in ("actor", "opponent")},
        "called_pots": {side: sum(row[side + "_called_pots"] for row in values)
                        for side in ("actor", "opponent")},
    }


def read_run(client: Client, run_id: str, *, workers: int = 8,
             bootstrap_samples: int = 5000,
             opening_hashes: dict[int, str] | None = None,
             spec_name: str = SPEC_NAME,
             task_namespace: str = "league_v4") -> LeagueRun:
    """Retrieve and verify every scored game of one completed league evaluation."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if opening_hashes is None:
        opening_hashes = {seed: row["state_sha256"] for seed, row in verify_openings().items()
                          if row["split"] == "test"}
    expected_seeds = {TEST_SEED_BASE + rack for rack in range(TEST_OPENINGS)}
    if set(opening_hashes) != expected_seeds:
        raise ValueError("Local opening hashes do not cover exactly 40 held-out racks")
    run = client.evals.runs.retrieve(run_id)
    if run.status != "completed" or run.reward_mean is None:
        raise ValueError(f"{run_id} is not a completed, graded evaluation")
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
    mapping, opponent, opponent_id, runtime_id = _task_map(
        client, run.bench_id, spec_name=spec_name,
        task_namespace=task_namespace)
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
                                       opening_hashes[mapping[item.task_id][0]]), rewards))
    rows = {(row["rack_seed"], row["actor_seat"]): row for row in audited}
    if len(rows) != GAME_COUNT:
        raise ValueError(f"{run_id} has duplicate opening-seat explanations")
    empirical_mean = mean(row["native_reward"] for row in audited)
    _equal(run.reward_mean, empirical_mean, "run reward mean", (0, 0), tolerance=1e-5)
    if live.final_reward_mean is not None:
        _equal(live.final_reward_mean, empirical_mean, "final progress reward mean",
               (0, 0), tolerance=1e-5)
    options = tuple(getattr(run.options, name) for name in OPTION_NAMES)
    return LeagueRun(run_id, run.bench_id, run.base_model_slug, options,
                     opponent, opponent_id, runtime_id, rows,
                     _summary(run_id, run, rows, opponent, opponent_id,
                              runtime_id, bootstrap_samples))


def compare_runs(baseline: LeagueRun, candidate: LeagueRun,
                 *, bootstrap_samples: int = 5000,
                 allow_prompt_ablation: bool = False) -> dict:
    """Compare candidate minus baseline by opening and seat, resampling 40 racks."""
    if (baseline.model != candidate.model or baseline.options != candidate.options or
            baseline.opponent != candidate.opponent or
            baseline.opponent_id != candidate.opponent_id or
            (not allow_prompt_ablation and (baseline.bench_id != candidate.bench_id or
                                            baseline.runtime_id != candidate.runtime_id))):
        raise ValueError("Runs differ in spec, model, inference settings, or opponent")
    if (allow_prompt_ablation and
            baseline.summary["checkpoint_id"] != candidate.summary["checkpoint_id"]):
        raise ValueError("Prompt ablation requires the same checkpoint in both runs")
    expected = {(TEST_SEED_BASE + rack, seat) for rack in range(TEST_OPENINGS)
                for seat in (0, 1)}
    if set(baseline.rows) != expected or set(candidate.rows) != expected:
        raise ValueError("Runs lack the same complete opening-seat pairs")
    for identity in expected:
        if baseline.rows[identity]["opening_sha256"] != candidate.rows[identity]["opening_sha256"]:
            raise ValueError(f"Opening hash changed between runs for {identity}")
    deltas = {identity: candidate.rows[identity]["outcome"] - baseline.rows[identity]["outcome"]
              for identity in expected}
    rack_deltas = [(deltas[TEST_SEED_BASE + rack, 0] +
                    deltas[TEST_SEED_BASE + rack, 1]) / 2
                   for rack in range(TEST_OPENINGS)]
    reward_deltas = {identity: candidate.rows[identity]["native_reward"] -
                     baseline.rows[identity]["native_reward"] for identity in expected}
    rack_reward_deltas = [(reward_deltas[TEST_SEED_BASE + rack, 0] +
                           reward_deltas[TEST_SEED_BASE + rack, 1]) / 2
                          for rack in range(TEST_OPENINGS)]
    return {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_checkpoint_id": baseline.summary["checkpoint_id"],
        "candidate_checkpoint_id": candidate.summary["checkpoint_id"],
        "paired_games": GAME_COUNT, "paired_racks": TEST_OPENINGS,
        "baseline_match_score": baseline.summary["match_score"],
        "candidate_match_score": candidate.summary["match_score"],
        "candidate_minus_baseline_match_score": round(mean(deltas.values()), 6),
        "paired_rack_bootstrap_match_score_95_percent_interval": _rack_bootstrap(rack_deltas, bootstrap_samples),
        "candidate_minus_baseline_reward": round(mean(reward_deltas.values()), 6),
        "paired_rack_bootstrap_reward_95_percent_interval": _rack_bootstrap(rack_reward_deltas, bootstrap_samples),
        "paired_outcomes": {
            "candidate_better": sum(delta > 0 for delta in deltas.values()),
            "same": sum(delta == 0 for delta in deltas.values()),
            "candidate_worse": sum(delta < 0 for delta in deltas.values()),
        },
        "by_actor_seat": {
            str(seat): {
                "baseline_match_score": round(mean(baseline.rows[TEST_SEED_BASE + rack, seat]["outcome"]
                                                   for rack in range(TEST_OPENINGS)), 6),
                "candidate_match_score": round(mean(candidate.rows[TEST_SEED_BASE + rack, seat]["outcome"]
                                                    for rack in range(TEST_OPENINGS)), 6),
            } for seat in (0, 1)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="One run, or baseline then candidate run")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    if len(args.run_ids) > 2:
        parser.error("provide one run or a baseline and candidate")
    if args.workers < 1 or args.bootstrap_samples < 1:
        parser.error("workers and bootstrap samples must be positive")
    client = Client()
    runs = [read_run(client, run_id, workers=args.workers,
                     bootstrap_samples=args.bootstrap_samples) for run_id in args.run_ids]
    output = {"runs": [run.summary for run in runs]}
    if len(runs) == 2:
        output["paired_comparison"] = compare_runs(runs[0], runs[1],
                                                    bootstrap_samples=args.bootstrap_samples)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
