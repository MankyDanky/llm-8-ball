"""Read-only audit of the strategic league's 80 old development games.

Usage:
    uv run python league_v9_report.py evr_baseline --expected-bench-id bm_... \
        --baseline-checkpoint-id cpt_...
    uv run python league_v9_report.py evr_baseline evr_candidate \
        --expected-bench-id bm_...

The two runs must use the same immutable spec, guarded runtime, model, frozen
step-49 opponent and inference settings. This 40-rack development gate is
separate from the fresh 100-rack final gate. No cloud writes occur here.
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
from league_v9.spec import DEFAULT_STEP49_DEPLOYMENT, SPEC_NAME, TEST_GAMES


ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
MAX_SHOTS = 80
REWARD_COMPONENT = "league_v9_reward"
OUTCOME_COMPONENT = "league_v9_match_outcome"
REWARD_VERSION = "league-v9-strategic-20pct"
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 200,
    "trajectory_timeout_seconds": 7200,
}
OPTION_FIELDS = (
    "reasoning_effort", "temperature", "top_p", "top_k",
    "max_output_tokens_per_turn", "max_output_tokens_per_trajectory",
    "max_turns_per_trajectory", "trajectory_timeout_seconds",
)
TASK_COMMAND = re.compile(
    r"python -u -m league_v9\.harness --episode-id (\d+) "
    r"--split test --opponent frozen --deployment-id (dpy_[A-Za-z0-9]+)"
)
ENDINGS = {"eight_ball", "invalid_actor_shot", "invalid_opponent_shot", "shot_limit"}
QUALITY_KINDS = {"foul", "legal_eight", "called_pot", "legal_safety",
                 "missed_call", "invalid_actor_shot"}


@dataclass(frozen=True)
class LeagueRun:
    run_id: str
    bench_id: str
    project_id: str
    checkpoint_id: str
    model: str
    options: tuple[Any, ...]
    opponent_id: str
    runtime_id: str
    rows: dict[tuple[int, int], dict]
    summary: dict


def _number(value: Any, name: str, identity: tuple[int, int]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{identity}: invalid {name}: {value!r}")
    return float(value)


def _count(value: Any, name: str, identity: tuple[int, int], upper: int) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"{identity}: invalid {name}: {value!r}")
    return value


def _close(left: Any, right: Any, name: str, identity: tuple[int, int],
           *, tolerance: float = 1e-6) -> None:
    if abs(_number(left, name, identity) - _number(right, name, identity)) > tolerance:
        raise ValueError(f"{identity}: {name} differs: {left!r} versus {right!r}")


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT).items
               if item.name == PROJECT]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {PROJECT} Trajectory project")
    return matches[0].agent_id


def task_map(client: Client, bench_id: str, *,
             expected_opponent_id: str = DEFAULT_STEP49_DEPLOYMENT
             ) -> tuple[dict[str, tuple[int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"{bench_id}: expected {SPEC_NAME}, got {spec.name!r}")
    mapping: dict[str, tuple[int, int]] = {}
    episodes: set[int] = set()
    runtimes: set[str] = set()
    for task in client.specs.tasks.list(bench_id, split="test", limit=100):
        match = TASK_COMMAND.fullmatch(task.run_command or "")
        if match is None:
            raise ValueError(f"{task.task_id}: unexpected test command")
        episode, deployment = int(match.group(1)), match.group(2)
        if (episode not in range(TEST_GAMES) or episode in episodes or
                not isinstance(task.task_id, str) or not task.task_id or
                task.task_id in mapping or task.split != "test" or
                task.label != f"league-v9-test-{episode:05d}" or
                not task.runtime_id or deployment != expected_opponent_id or
                not task.env_vars or "POOL_MATCH_ORG_KEY" not in task.env_vars):
            raise ValueError(f"{task.task_id}: duplicate or invalid held-out task")
        mapping[task.task_id] = (TEST_SEED_BASE + episode // 2, episode % 2)
        episodes.add(episode)
        runtimes.add(task.runtime_id)
    if episodes != set(range(TEST_GAMES)) or len(mapping) != TEST_GAMES:
        raise ValueError(f"{bench_id}: incomplete paired development split")
    if len(runtimes) != 1:
        raise ValueError(f"{bench_id}: mixed held-out runtimes")
    return mapping, next(iter(runtimes))


def _quality(record: dict, identity: tuple[int, int]) -> float:
    if not isinstance(record, dict):
        raise ValueError(f"{identity}: malformed shot quality record")
    quality = _number(record.get("quality"), "shot quality", identity)
    if not 0 <= quality <= 1:
        raise ValueError(f"{identity}: shot quality outside [0,1]")
    kind = record.get("kind")
    if kind not in QUALITY_KINDS:
        raise ValueError(f"{identity}: invalid quality kind {kind!r}")
    opportunity = record.get("successor_opportunity")
    if kind in {"called_pot", "legal_safety", "missed_call"}:
        opportunity = _number(opportunity, "successor opportunity", identity)
        if not 0 <= opportunity <= 1:
            raise ValueError(f"{identity}: successor opportunity outside [0,1]")
        expected = {
            "called_pot": lambda: 0.58 + 0.30 * opportunity,
            "legal_safety": lambda: 0.15 + 0.55 * (1 - opportunity),
            "missed_call": lambda: 0.05 + 0.35 * (1 - opportunity),
        }[kind]()
    else:
        if opportunity is not None:
            raise ValueError(f"{identity}: unexpected successor opportunity")
        expected = 1.0 if kind == "legal_eight" else 0.0
    _close(quality, round(expected, 6), "shot quality formula", identity)
    return quality


def audit_reward(client: Client, item: Any, identity: tuple[int, int],
                 opening_hash: str) -> dict:
    trajectory = client.trajectories.retrieve(
        item.trajectory_id, include_reward_components=True,
    )
    if trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE":
        raise ValueError(f"{item.trajectory_id}: expected completed ENV_DONE trajectory")
    if trajectory.task_id is not None and trajectory.task_id != item.task_id:
        raise ValueError(f"{item.trajectory_id}: trajectory/task mapping differs")
    _close(trajectory.reward, item.reward, "trajectory reward", identity)
    components = trajectory.reward_components or []
    rewards = [part for part in components if part.name == REWARD_COMPONENT]
    outcomes = [part for part in components if part.name == OUTCOME_COMPONENT]
    if len(components) != 2 or len(rewards) != 1 or len(outcomes) != 1:
        raise ValueError(f"{item.trajectory_id}: missing or duplicate native components")
    reward_part, outcome_part = rewards[0], outcomes[0]
    _close(reward_part.weight, 1, "reward component weight", identity)
    _close(outcome_part.weight, 0, "outcome component weight", identity)
    _close(reward_part.value, item.reward, "reward component", identity)
    if reward_part.scaled_value is not None:
        _close(reward_part.scaled_value, item.reward, "scaled reward", identity)
    try:
        details = json.loads(reward_part.explanation)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{item.trajectory_id}: invalid reward explanation") from exc
    if not isinstance(details, dict):
        raise ValueError(f"{item.trajectory_id}: reward explanation is not an object")
    seed, seat = identity
    episode = (seed - TEST_SEED_BASE) * 2 + seat
    if (type(details.get("episode_id")) is not int or
            type(details.get("rack_seed")) is not int or
            type(details.get("actor_seat")) is not int or
            details["episode_id"] != episode or details["rack_seed"] != seed or
            details["actor_seat"] != seat or details.get("split") != "test" or
            details.get("opening_sha256") != opening_hash or
            details.get("termination_reason") != "ENV_DONE" or
            details.get("reward_version") != REWARD_VERSION):
        raise ValueError(f"{item.trajectory_id}: explanation identity/version differs")
    winner = details.get("winner")
    if winner is not None and (type(winner) is not int or winner not in (0, 1)):
        raise ValueError(f"{identity}: invalid winner")
    expected_outcome = 0.5 if winner is None else float(winner == seat)
    _close(details.get("outcome"), expected_outcome, "outcome", identity)
    _close(outcome_part.value, expected_outcome, "native outcome component", identity)
    ending = details.get("ending")
    if ending not in ENDINGS:
        raise ValueError(f"{identity}: invalid ending {ending!r}")
    shots = _count(details.get("shots"), "shots", identity, MAX_SHOTS)
    actor_shots = _count(details.get("actor_shots"), "actor shots", identity, shots)
    opponent_shots = _count(details.get("opponent_shots"), "opponent shots", identity, shots)
    if actor_shots + opponent_shots != shots:
        raise ValueError(f"{identity}: shot counts differ")
    for side, side_shots in (("actor", actor_shots), ("opponent", opponent_shots)):
        _count(details.get(side + "_fouls"), side + " fouls", identity, side_shots)
        _count(details.get(side + "_called_pots"), side + " called pots", identity,
               side_shots)
    groups = details.get("groups")
    if groups not in (["open", "open"], ["solids", "stripes"], ["stripes", "solids"]):
        raise ValueError(f"{identity}: invalid final groups")
    invalid_action = details.get("invalid_action")
    if ending == "shot_limit":
        if winner is not None or shots != MAX_SHOTS or invalid_action is not None:
            raise ValueError(f"{identity}: inconsistent shot-limit ending")
    elif ending == "eight_ball":
        if winner is None or shots < 1 or invalid_action is not None:
            raise ValueError(f"{identity}: inconsistent eight-ball ending")
    elif (winner != (1 - seat if ending == "invalid_actor_shot" else seat) or
          not isinstance(invalid_action, str) or not invalid_action or shots >= MAX_SHOTS):
        raise ValueError(f"{identity}: inconsistent invalid-shot ending")
    records = details.get("actor_quality_records")
    if not isinstance(records, list):
        raise ValueError(f"{identity}: missing actor quality records")
    expected_records = actor_shots + int(ending == "invalid_actor_shot")
    if len(records) != expected_records:
        raise ValueError(f"{identity}: quality record count differs from actor shots")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError(f"{identity}: malformed actor quality record")
    if ending == "invalid_actor_shot" and records[-1].get("kind") != "invalid_actor_shot":
        raise ValueError(f"{identity}: missing invalid actor shot quality")
    if ending != "invalid_actor_shot" and any(
            record.get("kind") == "invalid_actor_shot" for record in records):
        raise ValueError(f"{identity}: unexpected invalid actor shot quality")
    qualities = [_quality(record, identity) for record in records]
    # The frozen runtime uses Python 3.11, whose sum() adds these floats in
    # sequence. Python 3.12+ uses compensated summation, which can move a
    # six-decimal tie by one unit in the last place. Replay the runtime order.
    quality_total = 0.0
    for quality in qualities:
        quality_total += quality
    quality_mean = quality_total / len(qualities) if qualities else 0.5
    _close(details.get("actor_shot_quality"), quality_mean,
           "actor shot quality mean", identity, tolerance=5.1e-7)
    expected_reward = round(0.8 * expected_outcome + 0.2 * quality_mean, 6)
    _close(details.get("reward"), expected_reward, "80/20 reward formula", identity)
    _close(item.reward, expected_reward, "native 80/20 reward", identity)
    return {**details, "task_id": item.task_id,
            "trajectory_id": item.trajectory_id, "native_reward": float(item.reward)}


def percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def rack_bootstrap(values: list[float], *, samples: int = 5000) -> list[float]:
    if samples < 1 or not values:
        raise ValueError("Bootstrap requires positive samples and racks")
    rng = random.Random(20261125)
    distribution = sorted(mean(rng.choices(values, k=len(values)))
                          for _ in range(samples))
    return [round(percentile(distribution, fraction), 6) for fraction in (0.025, 0.975)]


def summarize(run_id: str, run: Any, rows: dict[tuple[int, int], dict],
              runtime_id: str, opponent_id: str, samples: int) -> dict:
    values = list(rows.values())
    rack_scores = [(rows[TEST_SEED_BASE + rack, 0]["outcome"] +
                    rows[TEST_SEED_BASE + rack, 1]["outcome"]) / 2
                   for rack in range(TEST_OPENINGS)]
    rack_win_rates = [(int(rows[TEST_SEED_BASE + rack, 0]["outcome"] == 1) +
                       int(rows[TEST_SEED_BASE + rack, 1]["outcome"] == 1)) / 2
                      for rack in range(TEST_OPENINGS)]
    return {
        "run_id": run_id, "bench_id": run.bench_id,
        "checkpoint_id": run.parent_checkpoint_id,
        "model": run.base_model_slug, "runtime_id": runtime_id,
        "opponent_deployment_id": opponent_id,
        "games": len(values), "racks": TEST_OPENINGS,
        "mean_reward": round(mean(row["native_reward"] for row in values), 6),
        "match_score": round(mean(row["outcome"] for row in values), 6),
        "win_rate": round(mean(row["outcome"] == 1 for row in values), 6),
        "wins": sum(row["outcome"] == 1 for row in values),
        "draws": sum(row["outcome"] == 0.5 for row in values),
        "losses": sum(row["outcome"] == 0 for row in values),
        "rack_bootstrap_match_score_95_percent_interval": rack_bootstrap(
            rack_scores, samples=samples,
        ),
        "rack_bootstrap_win_rate_95_percent_interval": rack_bootstrap(
            rack_win_rates, samples=samples,
        ),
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
        "endings": dict(Counter(row["ending"] for row in values)),
        "invalid_actor_shots": sum(row["ending"] == "invalid_actor_shot"
                                   for row in values),
        "invalid_opponent_shots": sum(row["ending"] == "invalid_opponent_shot"
                                      for row in values),
        "total_shots": sum(row["shots"] for row in values),
        "mean_shots_per_game": round(mean(row["shots"] for row in values), 6),
        "total_actor_shots": sum(row["actor_shots"] for row in values),
        "mean_actor_shots_per_game": round(
            mean(row["actor_shots"] for row in values), 6,
        ),
        "actor_fouls": sum(row["actor_fouls"] for row in values),
        "actor_called_pots": sum(row["actor_called_pots"] for row in values),
        "actor_quality_mean": round(mean(row["actor_shot_quality"] for row in values), 6),
    }


def read_run(client: Client, run_id: str, *, expected_bench_id: str | None = None,
             expected_checkpoint_id: str | None = None,
             expected_source_training_id: str | None = None,
             expected_project_id: str | None = None,
             expected_model: str = MODEL,
             expected_opponent_id: str = DEFAULT_STEP49_DEPLOYMENT,
             expected_options: dict | None = None,
             workers: int = 8, bootstrap_samples: int = 5000,
             opening_hashes: dict[int, str] | None = None) -> LeagueRun:
    if workers < 1 or bootstrap_samples < 1:
        raise ValueError("Workers and bootstrap samples must be positive")
    if expected_options is None:
        expected_options = INFERENCE
    if expected_project_id is None:
        expected_project_id = project_id(client)
    if opening_hashes is None:
        opening_hashes = {seed: item["state_sha256"]
                          for seed, item in verify_openings().items()
                          if item["split"] == "test"}
    if set(opening_hashes) != {TEST_SEED_BASE + rack for rack in range(TEST_OPENINGS)}:
        raise ValueError("Local opening hashes do not cover 40 frozen development racks")
    run = client.evals.runs.retrieve(run_id)
    if (run.status != "completed" or run.reward_mean is None or
            run.agent_id != expected_project_id or
            run.base_model_slug != expected_model or not run.parent_checkpoint_id or
            (expected_bench_id is not None and run.bench_id != expected_bench_id) or
            (expected_checkpoint_id is not None and
             run.parent_checkpoint_id != expected_checkpoint_id)):
        raise ValueError(f"{run_id}: source/spec/project/model/checkpoint/status differs")
    if expected_source_training_id is not None:
        source = client.rl.runs.retrieve(expected_source_training_id)
        checkpoints = client.rl.checkpoints.list(expected_source_training_id)
        if (source.agent_id != expected_project_id or
                source.base_model_slug != expected_model or
                not any(checkpoint.checkpoint_id == run.parent_checkpoint_id and
                        checkpoint.training_run_id == expected_source_training_id and
                        checkpoint.is_deployable for checkpoint in checkpoints)):
            raise ValueError(f"{run_id}: checkpoint is not from the expected source run")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != TEST_GAMES or
            selection.available_task_count != TEST_GAMES or
            run.total_rollouts != TEST_GAMES):
        raise ValueError(f"{run_id}: not the complete 80-game development split")
    if run.options is None:
        raise ValueError(f"{run_id}: missing inference options")
    for name, value in expected_options.items():
        if getattr(run.options, name, None) != value:
            raise ValueError(f"{run_id}: inference option {name} differs")
    options = tuple(getattr(run.options, name, None) for name in OPTION_FIELDS)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != TEST_GAMES or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != TEST_GAMES or
            any(getattr(live, name) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts",
            ))):
        raise ValueError(f"{run_id}: incomplete, failed, or cancelled games")
    mapping, runtime_id = task_map(
        client, run.bench_id, expected_opponent_id=expected_opponent_id,
    )
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != TEST_GAMES or
            {item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != TEST_GAMES):
        raise ValueError(f"{run_id}: missing, duplicate, or unknown native rewards")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        audited = list(executor.map(
            lambda item: audit_reward(client, item, mapping[item.task_id],
                                      opening_hashes[mapping[item.task_id][0]]),
            rewards,
        ))
    rows = {(row["rack_seed"], row["actor_seat"]): row for row in audited}
    if set(rows) != {(TEST_SEED_BASE + rack, seat)
                    for rack in range(TEST_OPENINGS) for seat in (0, 1)}:
        raise ValueError(f"{run_id}: missing opening-seat pairs")
    empirical = mean(row["native_reward"] for row in audited)
    _close(run.reward_mean, empirical, "run reward mean", (0, 0), tolerance=1e-5)
    if live.final_reward_mean is not None:
        _close(live.final_reward_mean, empirical, "progress reward mean", (0, 0),
               tolerance=1e-5)
    return LeagueRun(
        run_id, run.bench_id, run.agent_id, run.parent_checkpoint_id,
        run.base_model_slug, options, expected_opponent_id, runtime_id, rows,
        summarize(run_id, run, rows, runtime_id, expected_opponent_id,
                  bootstrap_samples),
    )


def compare_runs(baseline: LeagueRun, candidate: LeagueRun, *,
                 bootstrap_samples: int = 5000) -> dict:
    if (baseline.bench_id != candidate.bench_id or
            baseline.project_id != candidate.project_id or
            baseline.model != candidate.model or
            baseline.options != candidate.options or
            baseline.opponent_id != candidate.opponent_id or
            baseline.runtime_id != candidate.runtime_id):
        raise ValueError("Runs differ in spec, model, options, opponent, or runtime")
    expected = {(TEST_SEED_BASE + rack, seat)
                for rack in range(TEST_OPENINGS) for seat in (0, 1)}
    if set(baseline.rows) != expected or set(candidate.rows) != expected:
        raise ValueError("Runs lack the same complete opening-seat pairs")
    deltas = {}
    win_deltas = {}
    for identity in expected:
        before, after = baseline.rows[identity], candidate.rows[identity]
        if before["opening_sha256"] != after["opening_sha256"] or \
                before["task_id"] != after["task_id"]:
            raise ValueError(f"{identity}: opening or task changed")
        deltas[identity] = after["outcome"] - before["outcome"]
        win_deltas[identity] = int(after["outcome"] == 1) - int(before["outcome"] == 1)
    rack_outcomes = [(deltas[TEST_SEED_BASE + rack, 0] +
                      deltas[TEST_SEED_BASE + rack, 1]) / 2
                     for rack in range(TEST_OPENINGS)]
    rack_wins = [(win_deltas[TEST_SEED_BASE + rack, 0] +
                  win_deltas[TEST_SEED_BASE + rack, 1]) / 2
                 for rack in range(TEST_OPENINGS)]
    return {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_checkpoint_id": baseline.checkpoint_id,
        "candidate_checkpoint_id": candidate.checkpoint_id,
        "paired_games": TEST_GAMES, "paired_racks": TEST_OPENINGS,
        "candidate_minus_baseline_match_score": round(mean(deltas.values()), 6),
        "paired_rack_bootstrap_match_score_95_percent_interval": rack_bootstrap(
            rack_outcomes, samples=bootstrap_samples,
        ),
        "candidate_minus_baseline_win_rate": round(mean(win_deltas.values()), 6),
        "paired_rack_bootstrap_win_rate_95_percent_interval": rack_bootstrap(
            rack_wins, samples=bootstrap_samples,
        ),
        "candidate_better_games": sum(delta > 0 for delta in deltas.values()),
        "same_outcome_games": sum(delta == 0 for delta in deltas.values()),
        "candidate_worse_games": sum(delta < 0 for delta in deltas.values()),
        "baseline_actor_fouls": sum(row["actor_fouls"] for row in baseline.rows.values()),
        "candidate_actor_fouls": sum(row["actor_fouls"] for row in candidate.rows.values()),
        "baseline_invalid_actor_shots": sum(
            row["ending"] == "invalid_actor_shot" for row in baseline.rows.values()),
        "candidate_invalid_actor_shots": sum(
            row["ending"] == "invalid_actor_shot" for row in candidate.rows.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="Baseline, then optional candidate")
    parser.add_argument("--expected-bench-id")
    parser.add_argument("--baseline-checkpoint-id")
    parser.add_argument("--candidate-checkpoint-id")
    parser.add_argument("--baseline-training-id")
    parser.add_argument("--candidate-training-id")
    parser.add_argument("--expected-opponent-deployment", default=DEFAULT_STEP49_DEPLOYMENT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--include-rows", action="store_true",
                        help="Include concise per-game native audit rows")
    args = parser.parse_args()
    if len(args.run_ids) > 2:
        parser.error("provide one baseline, then optionally one candidate")
    client = Client()
    if client.organizations.retrieve_current()["organization_key"] != ORG:
        raise ValueError(f"Expected Trajectory organization {ORG}")
    project = project_id(client)
    runs = [read_run(
        client, run_id, expected_bench_id=args.expected_bench_id,
        expected_checkpoint_id=(args.baseline_checkpoint_id if index == 0
                                else args.candidate_checkpoint_id),
        expected_source_training_id=(args.baseline_training_id if index == 0
                                     else args.candidate_training_id),
        expected_project_id=project,
        expected_opponent_id=args.expected_opponent_deployment,
        workers=args.workers, bootstrap_samples=args.bootstrap_samples,
    ) for index, run_id in enumerate(args.run_ids)]
    result = {"runs": [run.summary for run in runs]}
    if args.include_rows:
        result["native_rows"] = [
            [{key: row[key] for key in (
                "episode_id", "rack_seed", "actor_seat", "task_id",
                "trajectory_id", "opening_sha256", "winner", "ending",
                "outcome", "native_reward", "actor_shot_quality",
                "shots", "actor_shots", "opponent_shots", "actor_fouls",
                "actor_called_pots",
            )} for _, row in sorted(run.rows.items())]
            for run in runs
        ]
    if len(runs) == 2:
        result["paired_comparison"] = compare_runs(
            runs[0], runs[1], bootstrap_samples=args.bootstrap_samples,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
