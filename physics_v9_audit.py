"""Read-only audit and paired comparison of guarded strategic-shot evaluations.

Usage:
    uv run python physics_v9_audit.py evr_baseline --expected-bench-id bm_... \
        --expected-baseline-checkpoint cpt_...
    uv run python physics_v9_audit.py evr_baseline evr_candidate \
        --expected-bench-id bm_... --baseline-training-id trn_... \
        --candidate-training-id trn_...

The test set contains 1,200 distinct shots drawn from 141 racks. Confidence
intervals resample entire rack clusters and weight each sampled shot equally.
This script uses only Trajectory read endpoints; it creates no evaluations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import mean
from typing import Any

from trajectory import Client

from physics_v6.tasks import TEST_TARGETS, load_task, state_fingerprint
from physics_v9.spec import SPEC_NAME, TEST_COUNT


ORG_KEY = "sf-hackathon"
PROJECT_NAME = "eight-ball-shot-selection"
DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
REWARD_COMPONENT = "v6_shot_reward"
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 1280,
}
OPTION_FIELDS = (
    "reasoning_effort", "temperature", "top_p", "top_k",
    "max_output_tokens_per_turn", "max_output_tokens_per_trajectory",
    "max_turns_per_trajectory", "trajectory_timeout_seconds",
)
TASK_COMMAND = re.compile(
    r"python -u -m physics_v6\.harness --task-id (\d+) --split test"
)
REWARD_KINDS = {
    "foul", "win", "legal_break", "called_pot", "missed_call", "legal_safety",
}


@dataclass(frozen=True)
class ShotRun:
    run_id: str
    bench_id: str
    project_id: str
    checkpoint_id: str
    model: str
    options: tuple[Any, ...]
    runtime_id: str
    rows: dict[int, dict]
    summary: dict


def _number(value: Any, name: str, task_id: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"test task {task_id}: invalid {name}: {value!r}")
    return float(value)


def _close(left: Any, right: Any, name: str, task_id: int, *, tolerance: float = 1e-6) -> None:
    if abs(_number(left, name, task_id) - _number(right, name, task_id)) > tolerance:
        raise ValueError(f"test task {task_id}: {name} differs: {left!r} versus {right!r}")


def project_id(client: Client) -> str:
    matches = [project for project in client.projects.list(search=PROJECT_NAME).items
               if project.name == PROJECT_NAME]
    if len(matches) != 1:
        raise ValueError(f"Expected one Trajectory project named {PROJECT_NAME}")
    return matches[0].agent_id


def task_map(client: Client, bench_id: str) -> tuple[dict[str, dict], str]:
    """Check the remote test manifest against every local frozen task index."""
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"{bench_id}: unexpected spec name {spec.name!r}")
    mapping: dict[str, dict] = {}
    indices: set[int] = set()
    runtimes: set[str] = set()
    for item in client.specs.tasks.list(bench_id, split="test", limit=100):
        match = TASK_COMMAND.fullmatch(item.run_command or "")
        if match is None:
            raise ValueError(f"{item.task_id}: unexpected test command")
        index = int(match.group(1))
        if (index not in range(TEST_COUNT) or index in indices or
                not isinstance(item.task_id, str) or not item.task_id or
                item.task_id in mapping or item.split != "test" or
                item.label != f"v9-shot-test-{index:06d}" or not item.runtime_id):
            raise ValueError(f"{item.task_id}: duplicate or invalid held-out task")
        row = load_task(index, "test")
        if (row.get("id") != index or row.get("split") != "test" or
                row.get("scenario") not in TEST_TARGETS or
                type(row.get("rack_seed")) is not int):
            raise ValueError(f"test task {index}: invalid frozen local row")
        mapping[item.task_id] = {
            "index": index, "scenario": row["scenario"],
            "rack_seed": row["rack_seed"], "state_sha256": state_fingerprint(row),
        }
        indices.add(index)
        runtimes.add(item.runtime_id)
    if indices != set(range(TEST_COUNT)) or len(mapping) != TEST_COUNT:
        raise ValueError(f"{bench_id}: incomplete 1,200-shot held-out manifest")
    if len(runtimes) != 1:
        raise ValueError(f"{bench_id}: mixed held-out runtimes")
    return mapping, next(iter(runtimes))


def _expected_reward(explanation: dict, task_id: int) -> float:
    kind = explanation.get("reward_kind")
    if kind not in REWARD_KINDS:
        raise ValueError(f"test task {task_id}: invalid reward kind {kind!r}")
    base = _number(explanation.get("reward_v3"), "v3 reward", task_id)
    if not 0 <= base <= 1:
        raise ValueError(f"test task {task_id}: v3 reward outside [0,1]")
    opportunity = explanation.get("successor_opportunity")
    if kind in {"called_pot", "legal_safety"}:
        opportunity = _number(opportunity, "successor opportunity", task_id)
        if not 0 <= opportunity <= 1:
            raise ValueError(f"test task {task_id}: successor opportunity outside [0,1]")
        expected = (min(0.95, base + 0.15 * opportunity) if kind == "called_pot"
                    else 0.06 + 0.24 * (1 - opportunity))
    else:
        if opportunity is not None:
            raise ValueError(f"test task {task_id}: unexpected successor opportunity")
        expected = base
    return round(max(0.0, min(1.0, expected)), 6)


def audit_reward(client: Client, item: Any, identity: dict) -> dict:
    """Require one completed ENV_DONE trajectory with the exact v6 scalar."""
    index = identity["index"]
    trajectory = client.trajectories.retrieve(
        item.trajectory_id, include_reward_components=True,
    )
    if trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE":
        raise ValueError(f"{item.trajectory_id}: expected a completed ENV_DONE trajectory")
    if trajectory.task_id is not None and trajectory.task_id != item.task_id:
        raise ValueError(f"{item.trajectory_id}: trajectory/task mapping differs")
    reward = _number(item.reward, "native reward", index)
    if not 0 <= reward <= 1:
        raise ValueError(f"test task {index}: native reward outside [0,1]")
    _close(trajectory.reward, reward, "trajectory reward", index)
    components = trajectory.reward_components or []
    if len(components) != 1 or components[0].name != REWARD_COMPONENT:
        raise ValueError(f"{item.trajectory_id}: expected one {REWARD_COMPONENT} component")
    component = components[0]
    _close(component.weight, 1, "reward weight", index)
    _close(component.value, reward, "component reward", index)
    if component.scaled_value is not None:
        _close(component.scaled_value, reward, "scaled reward", index)
    try:
        details = json.loads(component.explanation)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{item.trajectory_id}: invalid reward explanation") from exc
    if not isinstance(details, dict):
        raise ValueError(f"{item.trajectory_id}: reward explanation is not an object")
    if details.get("schema_valid") is False:
        # The v6 harness deliberately scores malformed model actions as zero
        # and completes the native trajectory. Keep them in the denominator.
        if (set(details) != {"schema_valid", "invalid_action"} or
                not isinstance(details["invalid_action"], str) or
                not details["invalid_action"].strip() or reward != 0):
            raise ValueError(f"{item.trajectory_id}: invalid-action grade is inconsistent")
        return {
            **identity, "task_id": item.task_id,
            "trajectory_id": item.trajectory_id, "reward": 0.0,
            "reward_kind": "invalid_action", "intent": None,
        }
    if details.get("schema_valid") is not True:
        raise ValueError(f"{item.trajectory_id}: missing shot schema status")
    if details.get("intent") not in {"pot", "safety", "break"}:
        raise ValueError(f"{item.trajectory_id}: invalid shot intent")
    expected = _expected_reward(details, index)
    _close(details.get("reward_v6"), expected, "v6 reward formula", index)
    _close(reward, expected, "native reward formula", index)
    return {
        **identity, "task_id": item.task_id,
        "trajectory_id": item.trajectory_id, "reward": reward,
        "reward_kind": details["reward_kind"],
        "intent": details["intent"],
    }


def percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def rack_bootstrap(rows: dict[int, dict], *, key: str, samples: int = 5000) -> list[float]:
    """Resample racks, keeping all their shots; retain the shot-weighted mean."""
    if samples < 1 or not rows:
        raise ValueError("Bootstrap requires positive samples and nonempty rows")
    clusters: dict[int, list[float]] = defaultdict(list)
    for row in rows.values():
        clusters[row["rack_seed"]].append(_number(row[key], key, row["index"]))
    racks = sorted(clusters)
    totals = [(sum(clusters[rack]), len(clusters[rack])) for rack in racks]
    rng = random.Random(20261125)
    distribution = []
    for _ in range(samples):
        picked = rng.choices(totals, k=len(totals))
        distribution.append(sum(total for total, _ in picked) /
                            sum(count for _, count in picked))
    distribution.sort()
    return [round(percentile(distribution, fraction), 6) for fraction in (0.025, 0.975)]


def rack_mean_summary(rows: dict[int, dict], *, key: str) -> dict:
    clusters: dict[int, list[float]] = defaultdict(list)
    for row in rows.values():
        clusters[row["rack_seed"]].append(_number(row[key], key, row["index"]))
    rack_means = sorted(mean(values) for values in clusters.values())
    return {
        "min": round(rack_means[0], 6),
        "p10": round(percentile(rack_means, 0.1), 6),
        "median": round(percentile(rack_means, 0.5), 6),
        "p90": round(percentile(rack_means, 0.9), 6),
        "max": round(rack_means[-1], 6),
    }


def summarize(run_id: str, run: Any, runtime_id: str,
              rows: dict[int, dict], samples: int) -> dict:
    rewards = [row["reward"] for row in rows.values()]
    by_scenario = {}
    for scenario in TEST_TARGETS:
        subset = [row for row in rows.values() if row["scenario"] == scenario]
        if len(subset) != TEST_TARGETS[scenario]:
            raise ValueError(f"Scenario {scenario}: unexpected held-out count")
        by_scenario[scenario] = {
            "shots": len(subset),
            "mean_reward": round(mean(row["reward"] for row in subset), 6),
            "reward_kinds": dict(Counter(row["reward_kind"] for row in subset)),
        }
    rack_sizes = Counter(row["rack_seed"] for row in rows.values())
    return {
        "run_id": run_id, "bench_id": run.bench_id,
        "checkpoint_id": run.parent_checkpoint_id, "model": run.base_model_slug,
        "runtime_id": runtime_id, "status": run.status,
        "shots": len(rows), "racks": len(rack_sizes),
        "shots_per_rack": {"min": min(rack_sizes.values()),
                           "max": max(rack_sizes.values()),
                           "mean": round(mean(rack_sizes.values()), 3)},
        "rack_mean_reward_distribution": rack_mean_summary(rows, key="reward"),
        "mean_reward": round(mean(rewards), 6),
        "rack_bootstrap_reward_95_percent_interval": rack_bootstrap(
            rows, key="reward", samples=samples,
        ),
        "reward_kinds": dict(Counter(row["reward_kind"] for row in rows.values())),
        "by_scenario": by_scenario,
    }


def read_run(client: Client, run_id: str, *, expected_bench_id: str | None = None,
             expected_checkpoint_id: str | None = None,
             expected_source_training_id: str | None = None,
             expected_project_id: str | None = None,
             expected_model: str = DEFAULT_MODEL,
             expected_options: dict | None = None,
             workers: int = 8, bootstrap_samples: int = 5000) -> ShotRun:
    """Fail closed unless all 1,200 exact test tasks have native, complete grades."""
    if workers < 1 or bootstrap_samples < 1:
        raise ValueError("Workers and bootstrap samples must be positive")
    if expected_options is None:
        expected_options = INFERENCE
    if expected_project_id is None:
        expected_project_id = project_id(client)
    run = client.evals.runs.retrieve(run_id)
    if (run.status != "completed" or run.reward_mean is None or
            run.agent_id != expected_project_id or
            run.base_model_slug != expected_model or
            not run.parent_checkpoint_id or
            (expected_bench_id is not None and run.bench_id != expected_bench_id) or
            (expected_checkpoint_id is not None and
             run.parent_checkpoint_id != expected_checkpoint_id)):
        raise ValueError(f"{run_id}: spec, project, model, checkpoint, or status differs")
    if expected_source_training_id is not None:
        source = client.rl.runs.retrieve(expected_source_training_id)
        checkpoints = client.rl.checkpoints.list(expected_source_training_id)
        if (source.agent_id != expected_project_id or
                source.base_model_slug != expected_model or
                not any(checkpoint.checkpoint_id == run.parent_checkpoint_id and
                        checkpoint.training_run_id == expected_source_training_id and
                        checkpoint.base_model_slug == expected_model and
                        checkpoint.is_deployable for checkpoint in checkpoints)):
            raise ValueError(f"{run_id}: checkpoint is not from the expected source run")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != TEST_COUNT or
            selection.available_task_count != TEST_COUNT or
            run.total_rollouts != TEST_COUNT):
        raise ValueError(f"{run_id}: not the complete {TEST_COUNT}-shot test split")
    if run.options is None:
        raise ValueError(f"{run_id}: missing inference settings")
    for name, value in expected_options.items():
        if getattr(run.options, name, None) != value:
            raise ValueError(f"{run_id}: inference setting {name} differs")
    options = tuple(getattr(run.options, name, None) for name in OPTION_FIELDS)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != TEST_COUNT or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != TEST_COUNT or
            any(getattr(live, name) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts",
            ))):
        raise ValueError(f"{run_id}: incomplete, failed, or cancelled rollouts")
    mapping, runtime_id = task_map(client, run.bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != TEST_COUNT or
            {item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != TEST_COUNT):
        raise ValueError(f"{run_id}: missing, duplicate, or unknown native task rewards")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        audited = list(executor.map(
            lambda item: audit_reward(client, item, mapping[item.task_id]), rewards,
        ))
    rows = {row["index"]: row for row in audited}
    if set(rows) != set(range(TEST_COUNT)):
        raise ValueError(f"{run_id}: incomplete held-out task mapping")
    empirical = mean(row["reward"] for row in audited)
    _close(run.reward_mean, empirical, "run reward mean", -1, tolerance=1e-5)
    if live.final_reward_mean is not None:
        _close(live.final_reward_mean, empirical, "progress reward mean", -1,
               tolerance=1e-5)
    return ShotRun(
        run_id, run.bench_id, run.agent_id, run.parent_checkpoint_id,
        run.base_model_slug, options, runtime_id, rows,
        summarize(run_id, run, runtime_id, rows, bootstrap_samples),
    )


def compare_runs(baseline: ShotRun, candidate: ShotRun, *,
                 bootstrap_samples: int = 5000) -> dict:
    """Pair exact shots; bootstrap their deltas by source rack cluster."""
    if (baseline.bench_id != candidate.bench_id or
            baseline.project_id != candidate.project_id or
            baseline.model != candidate.model or
            baseline.options != candidate.options or
            baseline.runtime_id != candidate.runtime_id):
        raise ValueError("Runs differ in spec, project, model, options, or runtime")
    if (set(baseline.rows) != set(range(TEST_COUNT)) or
            set(candidate.rows) != set(range(TEST_COUNT))):
        raise ValueError("Runs do not contain the same full held-out task set")
    deltas: dict[int, dict] = {}
    for index, before in baseline.rows.items():
        after = candidate.rows[index]
        for name in ("task_id", "scenario", "rack_seed", "state_sha256"):
            if before[name] != after[name]:
                raise ValueError(f"test task {index}: {name} changed between runs")
        deltas[index] = {**before, "reward": after["reward"] - before["reward"]}
    values = [row["reward"] for row in deltas.values()]
    by_scenario = {
        scenario: {
            "shots": len(subset),
            "mean_reward_delta": round(mean(row["reward"] for row in subset), 6),
        }
        for scenario in TEST_TARGETS
        if (subset := [row for row in deltas.values() if row["scenario"] == scenario])
    }
    return {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "baseline_checkpoint_id": baseline.checkpoint_id,
        "candidate_checkpoint_id": candidate.checkpoint_id,
        "paired_shots": len(deltas),
        "paired_racks": len({row["rack_seed"] for row in deltas.values()}),
        "candidate_minus_baseline_reward": round(mean(values), 6),
        "rack_mean_reward_delta_distribution": rack_mean_summary(
            deltas, key="reward",
        ),
        "paired_rack_bootstrap_reward_95_percent_interval": rack_bootstrap(
            deltas, key="reward", samples=bootstrap_samples,
        ),
        "candidate_better_shots": sum(value > 0 for value in values),
        "same_reward_shots": sum(value == 0 for value in values),
        "candidate_worse_shots": sum(value < 0 for value in values),
        "baseline_fouls": sum(row["reward_kind"] == "foul"
                              for row in baseline.rows.values()),
        "candidate_fouls": sum(row["reward_kind"] == "foul"
                               for row in candidate.rows.values()),
        "baseline_invalid_actions": sum(row["reward_kind"] == "invalid_action"
                                        for row in baseline.rows.values()),
        "candidate_invalid_actions": sum(row["reward_kind"] == "invalid_action"
                                         for row in candidate.rows.values()),
        "by_scenario": by_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="Baseline then optional candidate")
    parser.add_argument("--expected-bench-id")
    parser.add_argument("--expected-baseline-checkpoint")
    parser.add_argument("--expected-candidate-checkpoint")
    parser.add_argument("--baseline-training-id")
    parser.add_argument("--candidate-training-id")
    parser.add_argument("--expected-model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    if len(args.run_ids) > 2:
        parser.error("provide one baseline, then optionally one candidate")
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise ValueError(f"Expected Trajectory organization {ORG_KEY}")
    project = project_id(client)
    runs = [read_run(
        client, run_id,
        expected_bench_id=args.expected_bench_id,
        expected_checkpoint_id=(args.expected_baseline_checkpoint if index == 0
                                else args.expected_candidate_checkpoint),
        expected_source_training_id=(args.baseline_training_id if index == 0
                                     else args.candidate_training_id),
        expected_project_id=project,
        expected_model=args.expected_model,
        workers=args.workers, bootstrap_samples=args.bootstrap_samples,
    ) for index, run_id in enumerate(args.run_ids)]
    result = {"runs": [run.summary for run in runs]}
    if len(runs) == 2:
        result["paired_comparison"] = compare_runs(
            runs[0], runs[1], bootstrap_samples=args.bootstrap_samples,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
