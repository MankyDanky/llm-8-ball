"""Read-only, paired comparison of two Qwen deployments against Claude and GPT.

Run after both deployments have completed the same match_cloud_v4 benchmark:

    .venv/bin/python match_cloud_v4_compare.py \
        --baseline-deployment dpy_... --candidate-deployment dpy_... \
        --baseline-claude evr_... --candidate-claude evr_... \
        --baseline-gpt evr_... --candidate-gpt evr_...

The match benchmark's managed actor is Claude or GPT, so its native reward is
the *opponent's* score. This report converts it to the Qwen checkpoint's score
only after checking every native grade, winner, opening, and seat assignment.
It creates no cloud resources.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass

from trajectory import Client

from match_cloud_v4_run import (GAME_COUNT, MODELS, OPTIONS, ORG_KEY,
                                RACK_SEEDS, SPEC_NAME, summarize_matches)


@dataclass(frozen=True)
class MatchRun:
    eval_id: str
    bench_id: str
    runtime_id: str
    runtime_hash: str
    model: str
    deployment_id: str
    checkpoint_id: str
    qwen_scores: dict[tuple[int, int], float]
    summary: dict


def verify_spec(client: Client, bench_id: str, deployment_id: str) -> tuple[dict[str, tuple[int, int]], str, str]:
    """Check all benchmark tasks and the fixed deployment selected by each."""
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"{bench_id} is not the frozen post-break match spec")
    tasks = list(client.specs.tasks.list(bench_id))
    expected = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
    identities: dict[str, tuple[int, int]] = {}
    runtime_ids = set()
    seen = set()
    for task in tasks:
        prefix = "v4-post-break-seed-"
        if not task.label.startswith(prefix):
            raise ValueError(f"Unexpected task label in {bench_id}: {task.label}")
        suffix = task.label[len(prefix):]
        try:
            seed_text, seat_text = suffix.split("-seat-")
            identity = int(seed_text), int(seat_text)
        except ValueError as exc:
            raise ValueError(f"Malformed match task label: {task.label}") from exc
        if (identity not in expected or identity in seen or
                task.split != "test" or
                task.run_command != (f"python -u /app/harness.py --seed {identity[0]} "
                                     f"--actor-seat {identity[1]}") or
                task.env_vars.get("POOL_BOT_DEPLOYMENT_ID") != deployment_id):
            raise ValueError(f"Unexpected task mapping or deployment: {task.label}")
        seen.add(identity)
        identities[task.task_id] = identity
        runtime_ids.add(task.runtime_id)
    if seen != expected or len(tasks) != GAME_COUNT or len(runtime_ids) != 1:
        raise ValueError(f"{bench_id} does not have {GAME_COUNT} paired tasks on one runtime")
    runtime_id = next(iter(runtime_ids))
    runtimes = [item for item in client.specs.runtimes.list(bench_id)
                if item.runtime_id == runtime_id]
    if len(runtimes) != 1 or not runtimes[0].content_hash:
        raise ValueError(f"{bench_id} lacks a verifiable runtime content hash")
    return identities, runtime_id, runtimes[0].content_hash


def read_match_run(client: Client, eval_id: str, model: str, deployment_id: str,
                   checkpoint_id: str) -> MatchRun:
    """Extract actual outcomes from completed, fully graded trajectories."""
    run = client.evals.runs.retrieve(eval_id)
    if run.status != "completed" or run.base_model_slug != model:
        raise ValueError(f"{eval_id} is not a completed {model} evaluation")
    if (run.task_selection.split != "test" or
            run.task_selection.selected_task_count != GAME_COUNT):
        raise ValueError(f"{eval_id} did not select all {GAME_COUNT} test games")
    options = {name: getattr(run.options, name) for name in OPTIONS}
    if options != OPTIONS:
        raise ValueError(f"{eval_id} changed the match inference options: {options}")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != GAME_COUNT):
        raise ValueError(f"{eval_id} lacks {GAME_COUNT} scored games: {progress}")
    # Trajectory keeps failed attempts in this cumulative counter after a
    # successful resume. The checks below require one final native reward and
    # an ENV_DONE trajectory for every distinct task, so recovered attempts do
    # not turn an otherwise complete match into a missing game.

    task_ids, runtime_id, runtime_hash = verify_spec(client, run.bench_id, deployment_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id))
    if len(rewards) != GAME_COUNT:
        raise ValueError(f"{eval_id} has {len(rewards)} native rewards")
    rows = []
    seen_tasks = set()
    qwen_scores = {}
    for item in rewards:
        if item.task_id not in task_ids or item.task_id in seen_tasks:
            raise ValueError(f"{eval_id} has an unexpected or repeated task reward")
        seen_tasks.add(item.task_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        if trajectory.termination_reason != "ENV_DONE":
            raise ValueError(f"{item.trajectory_id} ended {trajectory.termination_reason}")
        components = [part for part in trajectory.reward_components
                      if part.name == "match_result"]
        if len(components) != 1 or not components[0].explanation:
            raise ValueError(f"{item.trajectory_id} lacks one native match result")
        if components[0].value != item.reward:
            raise ValueError(f"{item.trajectory_id} reward differs from native result")
        summary = json.loads(components[0].explanation)
        identity = summary.get("seed"), summary.get("actor_seat")
        if identity != task_ids[item.task_id]:
            raise ValueError(f"{item.trajectory_id} summary differs from task identity")
        rows.append((item.reward, summary))
        qwen_scores[identity] = 1.0 - item.reward
    report = summarize_matches(rows)
    if abs(run.reward_mean - report["actor_match_score"]) > 0.0001:
        raise ValueError(f"{eval_id} native mean disagrees with individual games")
    return MatchRun(eval_id, run.bench_id, runtime_id, runtime_hash, model, deployment_id,
                    checkpoint_id, qwen_scores, report)


def compare_runs(baseline: MatchRun, candidate: MatchRun) -> dict:
    """Pair by opening and actor seat; resample whole racks for uncertainty."""
    if baseline.model != candidate.model:
        raise ValueError("The compared runs use different Claude/GPT models")
    if baseline.runtime_hash != candidate.runtime_hash:
        raise ValueError("The compared runs have different harness, prompt, or physics content")
    if baseline.qwen_scores.keys() != candidate.qwen_scores.keys():
        raise ValueError("The compared runs have different opening-seat identities")
    expected = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
    if baseline.qwen_scores.keys() != expected:
        raise ValueError("The compared runs lack a full paired rack set")
    deltas = {key: candidate.qwen_scores[key] - baseline.qwen_scores[key]
              for key in expected}
    rack_deltas = [(deltas[seed, 0] + deltas[seed, 1]) / 2
                   for seed in range(RACK_SEEDS)]
    rng = random.Random(20261125)
    bootstrap = sorted(sum(rng.choices(rack_deltas, k=RACK_SEEDS)) / RACK_SEEDS
                       for _ in range(5000))
    return {
        "model": baseline.model,
        "baseline_eval_id": baseline.eval_id,
        "candidate_eval_id": candidate.eval_id,
        "baseline_bench_id": baseline.bench_id,
        "candidate_bench_id": candidate.bench_id,
        "baseline_deployment_id": baseline.deployment_id,
        "candidate_deployment_id": candidate.deployment_id,
        "baseline_checkpoint_id": baseline.checkpoint_id,
        "candidate_checkpoint_id": candidate.checkpoint_id,
        "native_games_per_run": GAME_COUNT,
        "baseline_qwen_score": round(sum(baseline.qwen_scores.values()) / GAME_COUNT, 4),
        "candidate_qwen_score": round(sum(candidate.qwen_scores.values()) / GAME_COUNT, 4),
        "candidate_minus_baseline": round(sum(deltas.values()) / GAME_COUNT, 4),
        "paired_rack_bootstrap_95_percent_interval": [round(bootstrap[125], 4),
                                                      round(bootstrap[4874], 4)],
        "paired_games": {
            "candidate_better": sum(value > 0 for value in deltas.values()),
            "same_outcome": sum(value == 0 for value in deltas.values()),
            "candidate_worse": sum(value < 0 for value in deltas.values()),
        },
        "by_actor_seat": {
            str(seat): {
                "baseline_qwen_score": round(sum(baseline.qwen_scores[seed, seat]
                                                  for seed in range(RACK_SEEDS)) / RACK_SEEDS, 4),
                "candidate_qwen_score": round(sum(candidate.qwen_scores[seed, seat]
                                                   for seed in range(RACK_SEEDS)) / RACK_SEEDS, 4),
            }
            for seat in (0, 1)
        },
        "baseline_endings": baseline.summary["endings"],
        "candidate_endings": candidate.summary["endings"],
        "baseline_terminal_eight_outcomes": baseline.summary["terminal_eight_outcomes"],
        "candidate_terminal_eight_outcomes": candidate.summary["terminal_eight_outcomes"],
        "runtime_content_hash": baseline.runtime_hash,
        "baseline_runtime_id": baseline.runtime_id,
        "candidate_runtime_id": candidate.runtime_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline_deployment", "candidate_deployment",
                 "baseline_claude", "candidate_claude", "baseline_gpt", "candidate_gpt"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    args = parser.parse_args()
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}")
    deployments = {}
    for deployment_id in (args.baseline_deployment, args.candidate_deployment):
        deployment = client.deployments.retrieve(deployment_id)
        if not deployment.checkpoint_id or deployment.base_model_slug is None:
            raise ValueError(f"{deployment_id} is not a checkpoint deployment")
        deployments[deployment_id] = deployment
    reports = {}
    runs = {}
    for name, model in MODELS.items():
        baseline = read_match_run(client, getattr(args, "baseline_" + name), model,
                                  args.baseline_deployment,
                                  deployments[args.baseline_deployment].checkpoint_id)
        candidate = read_match_run(client, getattr(args, "candidate_" + name), model,
                                   args.candidate_deployment,
                                   deployments[args.candidate_deployment].checkpoint_id)
        runs[name] = (baseline, candidate)
        reports[name] = compare_runs(baseline, candidate)
    for index, label in ((0, "baseline"), (1, "candidate")):
        claude, gpt = runs["claude"][index], runs["gpt"][index]
        if claude.bench_id != gpt.bench_id:
            raise ValueError(f"{label} Claude/GPT runs use different benchmark specs")
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
