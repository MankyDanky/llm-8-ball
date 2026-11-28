"""Read-only native audit of the 200 fresh paired varied-break games.

Usage: uv run python -m break_gate_v11.report evr_step49 evr_candidate
The first run must use the committed playable step-49 checkpoint. The second
must use a different checkpoint on the exact same spec, runtime, opponent,
opening/seat pairs, model, and zero-temperature inference options.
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

from break_gate_v11.openings import TEST_OPENINGS, TEST_SEED_BASE, verify_openings
from break_gate_v11.spec import SPEC_NAME, TEST_GAMES
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT
from league_v8_run import INFERENCE, MODEL, ORG


BASELINE_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
BASELINE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MAX_SHOTS = 80
SHAPING_WEIGHT = 0.08
TASK_COMMAND = re.compile(
    r"python -u -m break_gate_v11\.harness --episode-id (\d+) "
    r"--deployment-id (dpy_[A-Za-z0-9]+)"
)
OPTION_NAMES = (
    "reasoning_effort", "temperature", "top_p", "top_k",
    "max_output_tokens_per_turn", "max_output_tokens_per_trajectory",
    "max_turns_per_trajectory", "trajectory_timeout_seconds",
)


@dataclass(frozen=True)
class FinalRun:
    run_id: str
    bench_id: str
    checkpoint_id: str
    model: str
    options: tuple[Any, ...]
    runtime_id: str
    runtime_hash: str
    opponent_deployment_id: str
    rows: dict[tuple[int, int], dict]
    summary: dict


def number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return float(value)


def count(value: Any, label: str, upper: int) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def equal(actual: Any, expected: Any, label: str, *, tolerance: float = 1e-6) -> None:
    if abs(number(actual, label) - number(expected, label)) > tolerance:
        raise ValueError(f"{label} mismatch: {actual!r} versus {expected!r}")


def task_map(client: Client, bench_id: str) -> tuple[dict[str, tuple[int, int]], str, str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"{bench_id} is not the sealed {SPEC_NAME} spec")
    if list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise ValueError("Varied-break spec unexpectedly contains training tasks")
    mapping: dict[str, tuple[int, int]] = {}
    episodes: set[int] = set()
    runtimes: set[str] = set()
    tasks = list(client.specs.tasks.list(bench_id, split="test", limit=TEST_GAMES))
    for task in tasks:
        match = TASK_COMMAND.fullmatch(task.run_command or "")
        if match is None:
            raise ValueError(f"Unexpected task command for {task.task_id}")
        episode, deployment = int(match.group(1)), match.group(2)
        if (episode not in range(TEST_GAMES) or episode in episodes or
                deployment != DEFAULT_STEP49_DEPLOYMENT or
                task.label != f"break-gate-v11-test-{episode:05d}" or
                task.split != "test" or not task.runtime_id or
                not task.task_id or task.task_id in mapping or
                not task.env_vars or "POOL_MATCH_ORG_KEY" not in task.env_vars):
            raise ValueError(f"Unexpected or duplicate task {task.task_id}")
        mapping[task.task_id] = (TEST_SEED_BASE + episode // 2, episode % 2)
        episodes.add(episode)
        runtimes.add(task.runtime_id)
    if episodes != set(range(TEST_GAMES)) or len(mapping) != TEST_GAMES or len(runtimes) != 1:
        raise ValueError("Varied-break spec lacks 200 unique paired games on one runtime")
    runtime_id = next(iter(runtimes))
    matching = [runtime for runtime in client.specs.runtimes.list(bench_id)
                if runtime.runtime_id == runtime_id]
    if len(matching) != 1 or not matching[0].content_hash:
        raise ValueError("Varied-break spec has no verifiable runtime content hash")
    return mapping, runtime_id, matching[0].content_hash


def audit_reward(client: Client, item: Any, identity: tuple[int, int],
                 opening: dict) -> dict:
    trajectory = client.trajectories.retrieve(item.trajectory_id,
                                              include_reward_components=True)
    if trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE":
        raise ValueError(f"{item.trajectory_id}: game is not native ENV_DONE")
    if trajectory.task_id is not None and trajectory.task_id != item.task_id:
        raise ValueError(f"{item.trajectory_id}: task identity changed")
    equal(trajectory.reward, item.reward, "trajectory reward")
    parts = trajectory.reward_components or []
    rewards = [part for part in parts if part.name == "league_v4_reward"]
    outcomes = [part for part in parts if part.name == "league_v4_match_outcome"]
    if (len(rewards) != 1 or len(outcomes) != 1 or
            rewards[0].weight != 1 or outcomes[0].weight != 0 or
            not rewards[0].explanation):
        raise ValueError(f"{item.trajectory_id}: missing native match components")
    equal(rewards[0].value, item.reward, "native reward")
    try:
        summary = json.loads(rewards[0].explanation)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{item.trajectory_id}: invalid reward explanation") from exc
    if not isinstance(summary, dict):
        raise ValueError(f"{item.trajectory_id}: reward explanation is not an object")
    seed, seat = identity
    expected_episode = (seed - TEST_SEED_BASE) * 2 + seat
    if (type(summary.get("episode_id")) is not int or
            type(summary.get("rack_seed")) is not int or
            type(summary.get("actor_seat")) is not int or
            summary["episode_id"] != expected_episode or
            summary["rack_seed"] != seed or summary["actor_seat"] != seat or
            summary.get("split") != "test" or
            summary.get("opening_sha256") != opening["state_sha256"] or
            summary.get("rack_geometry_sha256") != opening["geometry_sha256"] or
            summary.get("opening_phase") != "break" or
            summary.get("termination_reason") != "ENV_DONE"):
        raise ValueError(f"{item.trajectory_id}: opening or seat identity mismatch")
    winner = summary.get("winner")
    if winner is not None and (type(winner) is not int or winner not in (0, 1)):
        raise ValueError(f"{identity}: invalid winner")
    outcome = 0.5 if winner is None else float(winner == seat)
    equal(summary.get("outcome"), outcome, "explanation outcome")
    equal(outcomes[0].value, outcome, "native outcome")
    ending = summary.get("ending")
    if ending not in {"eight_ball", "invalid_actor_shot", "invalid_opponent_shot", "shot_limit"}:
        raise ValueError(f"{identity}: invalid ending {ending!r}")
    shots = count(summary.get("shots"), "shots", MAX_SHOTS)
    actor_shots = count(summary.get("actor_shots"), "actor shots", MAX_SHOTS)
    opponent_shots = count(summary.get("opponent_shots"), "opponent shots", MAX_SHOTS)
    if actor_shots + opponent_shots != shots:
        raise ValueError(f"{identity}: inconsistent shot count")
    if shots:
        potted = summary.get("break_pocketed")
        if (summary.get("first_shot_phase") != "break" or
                summary.get("break_shooter") != 0 or
                not isinstance(potted, list) or len(potted) != len(set(potted)) or
                any(ball not in {"cue", *(str(i) for i in range(1, 16))} for ball in potted) or
                type(summary.get("break_foul")) is not bool or
                summary.get("break_first_hit") not in (None, *(str(i) for i in range(1, 16))) or
                summary.get("break_winner_after") not in (None, 0, 1)):
            raise ValueError(f"{identity}: missing or invalid simulated opening break")
        expected_break_winner = (
            1 if summary["break_foul"] else 0) if "8" in potted else None
        if summary["break_winner_after"] != expected_break_winner:
            raise ValueError(f"{identity}: inconsistent eight-ball break ending")
        if expected_break_winner is not None and (shots != 1 or winner != expected_break_winner):
            raise ValueError(f"{identity}: game continued after a break winner")
    elif (summary.get("first_shot_phase") is not None or
          summary.get("break_shooter") is not None or
          summary.get("break_pocketed") != [] or
          summary.get("break_foul") is not None or
          summary.get("break_first_hit") is not None or
          summary.get("break_winner_after") is not None):
        raise ValueError(f"{identity}: invented break event without a simulated shot")
    for side, side_shots in (("actor", actor_shots), ("opponent", opponent_shots)):
        count(summary.get(side + "_fouls"), side + " fouls", side_shots)
        count(summary.get(side + "_called_pots"), side + " called pots", side_shots)
    if summary.get("groups") not in (["open", "open"], ["solids", "stripes"],
                                      ["stripes", "solids"]):
        raise ValueError(f"{identity}: invalid group assignment")
    invalid = summary.get("invalid_action")
    if ending == "shot_limit":
        if winner is not None or shots != MAX_SHOTS or invalid is not None:
            raise ValueError(f"{identity}: inconsistent shot limit")
    elif ending == "eight_ball":
        if winner is None or shots < 1 or invalid is not None:
            raise ValueError(f"{identity}: inconsistent eight-ball ending")
    elif (winner != (1 - seat if ending == "invalid_actor_shot" else seat) or
          not isinstance(invalid, str) or not invalid or shots >= MAX_SHOTS):
        raise ValueError(f"{identity}: inconsistent invalid-shot ending")
    quality = number(summary.get("actor_shot_quality"), "actor shot quality")
    if not 0 <= quality <= 1:
        raise ValueError(f"{identity}: shot quality outside [0,1]")
    expected_reward = round((1 - SHAPING_WEIGHT) * outcome + SHAPING_WEIGHT * quality, 6)
    equal(summary.get("reward"), expected_reward, "match reward formula")
    equal(item.reward, expected_reward, "native match reward")
    return summary | {"task_id": item.task_id, "trajectory_id": item.trajectory_id,
                      "native_reward": item.reward}


def bootstrap_ci(values: list[float], samples: int) -> list[float]:
    if samples < 1 or len(values) != TEST_OPENINGS:
        raise ValueError("Bootstrap requires all 100 rack-level values")
    rng = random.Random(20261126)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))

    def percentile(fraction: float) -> float:
        position = (len(draws) - 1) * fraction
        low = int(position)
        high = min(low + 1, len(draws) - 1)
        return draws[low] + (draws[high] - draws[low]) * (position - low)

    return [round(percentile(tail), 6) for tail in (0.025, 0.975)]


def summarize(run_id: str, run: Any, runtime_id: str, runtime_hash: str,
              rows: dict[tuple[int, int], dict],
              samples: int) -> dict:
    values = list(rows.values())
    rack_scores = [mean(rows[TEST_SEED_BASE + rack, seat]["outcome"] for seat in (0, 1))
                   for rack in range(TEST_OPENINGS)]
    rack_wins = [mean(float(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 1)
                      for seat in (0, 1)) for rack in range(TEST_OPENINGS)]
    actor_shots = sum(row["actor_shots"] for row in values)
    actor_fouls = sum(row["actor_fouls"] for row in values)
    wins = sum(row["outcome"] == 1 for row in values)
    return {
        "run_id": run_id,
        "bench_id": run.bench_id, "runtime_id": runtime_id,
        "runtime_content_hash": runtime_hash,
        "checkpoint_id": run.parent_checkpoint_id, "model": run.base_model_slug,
        "opponent_deployment_id": DEFAULT_STEP49_DEPLOYMENT,
        "games": TEST_GAMES, "paired_openings": TEST_OPENINGS,
        "wins": wins,
        "draws": sum(row["outcome"] == 0.5 for row in values),
        "losses": sum(row["outcome"] == 0 for row in values),
        "win_rate": round(wins / TEST_GAMES, 6),
        "paired_opening_bootstrap_win_rate_95_percent_interval": bootstrap_ci(rack_wins, samples),
        "match_score": round(mean(row["outcome"] for row in values), 6),
        "paired_opening_bootstrap_match_score_95_percent_interval": bootstrap_ci(rack_scores, samples),
        "actor_shots": actor_shots, "actor_fouls": actor_fouls,
        "simulated_breaks": sum(row["first_shot_phase"] == "break" for row in values),
        "first_shot_invalid_losses": sum(
            row["shots"] == 0 and row["ending"] == "invalid_actor_shot" for row in values),
        "eight_on_break_games": sum("8" in row["break_pocketed"] for row in values),
        "eight_on_break_actor_wins": sum(
            "8" in row["break_pocketed"] and row["break_winner_after"] == row["actor_seat"]
            for row in values),
        "break_fouls": sum(row["break_foul"] is True for row in values),
        "actor_fouls_per_shot": round(actor_fouls / actor_shots, 6) if actor_shots else None,
        "opponent_fouls": sum(row["opponent_fouls"] for row in values),
        "actor_called_pots": sum(row["actor_called_pots"] for row in values),
        "invalid_actor_shot_losses": sum(row["ending"] == "invalid_actor_shot" for row in values),
        "invalid_opponent_shot_wins": sum(row["ending"] == "invalid_opponent_shot" for row in values),
        "shot_limit_draws": sum(row["ending"] == "shot_limit" for row in values),
        "endings": dict(Counter(row["ending"] for row in values)),
        "mean_native_reward": round(mean(row["native_reward"] for row in values), 6),
        "by_actor_seat": {
            str(seat): {
                "wins": sum(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 1
                            for rack in range(TEST_OPENINGS)),
                "draws": sum(rows[TEST_SEED_BASE + rack, seat]["outcome"] == 0.5
                             for rack in range(TEST_OPENINGS)),
            } for seat in (0, 1)
        },
    }


def read_run(client: Client, run_id: str, *, workers: int = 8,
             bootstrap_samples: int = 5000,
             expected_bench_id: str | None = None,
             expected_checkpoint_id: str | None = None,
             expected_training_id: str | None = None) -> FinalRun:
    if workers < 1 or bootstrap_samples < 1:
        raise ValueError("workers and bootstrap samples must be positive")
    openings = verify_openings()
    run = client.evals.runs.retrieve(run_id)
    if (run.agent_id != PROJECT_ID or run.status != "completed" or run.reward_mean is None or
            run.base_model_slug != MODEL or not run.parent_checkpoint_id):
        raise ValueError(f"{run_id}: wrong model, checkpoint, or completion state")
    if expected_bench_id is not None and run.bench_id != expected_bench_id:
        raise ValueError(f"{run_id}: wrong immutable varied-break spec")
    if expected_checkpoint_id is not None and run.parent_checkpoint_id != expected_checkpoint_id:
        raise ValueError(f"{run_id}: wrong checkpoint")
    if expected_training_id is not None:
        training = client.rl.runs.retrieve(expected_training_id)
        if training.agent_id != PROJECT_ID or training.base_model_slug != MODEL:
            raise ValueError(f"{run_id}: source training run has wrong project or model")
        checkpoint = next(
            (item for item in client.rl.checkpoints.list(expected_training_id)
             if item.checkpoint_id == run.parent_checkpoint_id), None)
        if (checkpoint is None or checkpoint.training_run_id != expected_training_id or
                checkpoint.base_model_slug != MODEL or not checkpoint.is_deployable):
            raise ValueError(f"{run_id}: checkpoint is not owned by the expected training run")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != TEST_GAMES or
            selection.available_task_count != TEST_GAMES):
        raise ValueError(f"{run_id}: evaluation did not select all 200 varied-break games")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != TEST_GAMES or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != TEST_GAMES or
            live.failed_rollouts != 0 or live.cancelled_rollouts != 0 or
            live.running_rollouts != 0 or live.waiting_rollouts != 0 or
            live.awaiting_result_rollouts != 0):
        raise ValueError(f"{run_id}: incomplete, failed, or cancelled varied-break games")
    if run.options is None:
        raise ValueError(f"{run_id}: inference settings missing")
    for option, expected in INFERENCE.items():
        if getattr(run.options, option, None) != expected:
            raise ValueError(f"{run_id}: changed inference setting {option}")
    mapping, runtime_id, runtime_hash = task_map(client, run.bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=TEST_GAMES))
    if len(rewards) != TEST_GAMES:
        raise ValueError(f"{run_id}: expected one reward for each of 200 games")
    if (len({item.task_id for item in rewards}) != TEST_GAMES or
            len({item.trajectory_id for item in rewards}) != TEST_GAMES or
            any(item.task_id not in mapping for item in rewards)):
        raise ValueError(f"{run_id}: duplicate or unexpected task/trajectory reward")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        audited = list(executor.map(
            lambda item: audit_reward(client, item, mapping[item.task_id],
                                      openings[mapping[item.task_id][0]]),
            rewards,
        ))
    rows = {(row["rack_seed"], row["actor_seat"]): row for row in audited}
    if len(rows) != TEST_GAMES:
        raise ValueError(f"{run_id}: missing an opening/seat pair")
    equal(run.reward_mean, mean(row["native_reward"] for row in audited), "run reward mean",
          tolerance=1e-5)
    if live.final_reward_mean is not None:
        equal(live.final_reward_mean, run.reward_mean, "progress reward mean", tolerance=1e-5)
    summary = summarize(run_id, run, runtime_id, runtime_hash, rows, bootstrap_samples)
    return FinalRun(run_id, run.bench_id, run.parent_checkpoint_id,
                    run.base_model_slug,
                    tuple(getattr(run.options, name, None) for name in OPTION_NAMES),
                    runtime_id, runtime_hash, DEFAULT_STEP49_DEPLOYMENT, rows, summary)


def compare_runs(baseline: FinalRun, candidate: FinalRun,
                 *, bootstrap_samples: int = 5000) -> dict:
    if baseline.checkpoint_id != BASELINE_CHECKPOINT_ID:
        raise ValueError("First run must be the committed playable step-49 control")
    if candidate.checkpoint_id == baseline.checkpoint_id:
        raise ValueError("Candidate must use a different committed checkpoint")
    if (baseline.bench_id != candidate.bench_id or
            baseline.runtime_id != candidate.runtime_id or
            baseline.runtime_hash != candidate.runtime_hash or
            baseline.model != candidate.model or baseline.options != candidate.options or
            baseline.opponent_deployment_id != candidate.opponent_deployment_id):
        raise ValueError("Runs differ in spec, runtime, model, options, or frozen opponent")
    expected = {(TEST_SEED_BASE + rack, seat) for rack in range(TEST_OPENINGS)
                for seat in (0, 1)}
    if set(baseline.rows) != expected or set(candidate.rows) != expected:
        raise ValueError("Runs do not contain the same 200 opening/seat pairs")
    for identity in expected:
        if (baseline.rows[identity]["opening_sha256"] !=
                candidate.rows[identity]["opening_sha256"] or
                baseline.rows[identity]["rack_geometry_sha256"] !=
                candidate.rows[identity]["rack_geometry_sha256"]):
            raise ValueError(f"Opening differs between runs at {identity}")
    deltas = {identity: candidate.rows[identity]["outcome"] - baseline.rows[identity]["outcome"]
              for identity in expected}
    rack_deltas = [mean(deltas[TEST_SEED_BASE + rack, seat] for seat in (0, 1))
                   for rack in range(TEST_OPENINGS)]
    interval = bootstrap_ci(rack_deltas, bootstrap_samples)
    rack_win_deltas = [mean(
        float(candidate.rows[TEST_SEED_BASE + rack, seat]["outcome"] == 1) -
        float(baseline.rows[TEST_SEED_BASE + rack, seat]["outcome"] == 1)
        for seat in (0, 1)) for rack in range(TEST_OPENINGS)]
    return {
        "baseline_run_id": baseline.run_id, "candidate_run_id": candidate.run_id,
        "baseline_checkpoint_id": baseline.checkpoint_id,
        "candidate_checkpoint_id": candidate.checkpoint_id,
        "paired_games": TEST_GAMES, "paired_openings": TEST_OPENINGS,
        "baseline_wins": baseline.summary["wins"],
        "candidate_wins": candidate.summary["wins"],
        "candidate_minus_baseline_win_rate": round(mean(rack_win_deltas), 6),
        "paired_opening_bootstrap_win_rate_95_percent_interval": bootstrap_ci(
            rack_win_deltas, bootstrap_samples),
        "candidate_minus_baseline_match_score": round(mean(deltas.values()), 6),
        "paired_opening_bootstrap_match_score_95_percent_interval": interval,
        "actor_fouls": {"baseline": baseline.summary["actor_fouls"],
                        "candidate": candidate.summary["actor_fouls"]},
        "eight_on_break_games": {
            "baseline": baseline.summary["eight_on_break_games"],
            "candidate": candidate.summary["eight_on_break_games"],
        },
        "break_fouls": {"baseline": baseline.summary["break_fouls"],
                        "candidate": candidate.summary["break_fouls"]},
        "invalid_actor_shot_losses": {
            "baseline": baseline.summary["invalid_actor_shot_losses"],
            "candidate": candidate.summary["invalid_actor_shot_losses"],
        },
        "shot_limit_draws": {"baseline": baseline.summary["shot_limit_draws"],
                             "candidate": candidate.summary["shot_limit_draws"]},
        "paired_outcomes": {"candidate_better": sum(delta > 0 for delta in deltas.values()),
                            "same": sum(delta == 0 for delta in deltas.values()),
                            "candidate_worse": sum(delta < 0 for delta in deltas.values())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run_id")
    parser.add_argument("candidate_run_id")
    parser.add_argument("--candidate-training-id", required=True)
    parser.add_argument("--candidate-checkpoint-id", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    client = Client()
    if client.organizations.retrieve_current()["organization_key"] != ORG:
        raise ValueError(f"Expected Trajectory organization {ORG}")
    baseline = read_run(client, args.baseline_run_id, workers=args.workers,
                        bootstrap_samples=args.bootstrap_samples,
                        expected_checkpoint_id=BASELINE_CHECKPOINT_ID,
                        expected_training_id=BASELINE_TRAINING_ID)
    candidate = read_run(client, args.candidate_run_id, workers=args.workers,
                         bootstrap_samples=args.bootstrap_samples,
                         expected_bench_id=baseline.bench_id,
                         expected_checkpoint_id=args.candidate_checkpoint_id,
                         expected_training_id=args.candidate_training_id)
    print(json.dumps({"runs": [baseline.summary, candidate.summary],
                      "paired_comparison": compare_runs(
                          baseline, candidate, bootstrap_samples=args.bootstrap_samples)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
