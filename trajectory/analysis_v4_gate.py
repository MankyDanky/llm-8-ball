"""Audit the v4 step checkpoint against v3 pilots on identical held-out shots.

Usage: uv run python analysis_v4_gate.py EVAL_RUN_ID

The v3/v4 test records are identical. Their Trajectory task IDs differ, so this
script joins trajectories by the integer suffix of their task labels. Regular
shot uncertainty is estimated by resampling rack seeds with all shots from a
sampled rack kept together; these states are correlated within a rack.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from trajectory import Client

from analysis_v3 import paired_comparison, read_run


ROOT = Path(__file__).resolve().parent
TEST_TASKS = ROOT / "physics_v4" / "tasks.jsonl"
STEP25 = "evr_7b6a81ff42e64389888a3ae6deb8cd09"
STEP49 = "evr_2960b0dd98584ca6acd22657da84e59e"
EXPECTED_BENCH = "bm_c3a3af873c7342249af5543f97fc0d77"
EXPECTED_MODEL = "Qwen/Qwen3.6-35B-A3B"
EXPECTED_CHECKPOINT = "cpt_d0bd647c-3deb-4bf0-b3dc-b378467a9981"


def load_metadata() -> dict[int, dict]:
    metadata = {}
    with TEST_TASKS.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] != "test":
                continue
            ball_ids = {int(ball["id"]) for ball in row["balls"] if ball["id"] != "cue"}
            group = row["group"]
            eight_only = (group == "solids" and not ball_ids.intersection(range(1, 8))) or (
                group == "stripes" and not ball_ids.intersection(range(9, 16)))
            metadata[row["id"]] = {
                "phase": row["phase"],
                "rack_seed": row["rack_seed"],
                "eight_only": eight_only,
            }
    if set(metadata) != set(range(300)):
        raise RuntimeError("Expected exact held-out test indices 0..299")
    return metadata


def validate_run(summary: dict, rows: list[dict], metadata: dict[int, dict]) -> None:
    if summary["status"] != "completed" or summary["n_scored"] != 300:
        raise RuntimeError(f"Run {summary['run_id']} is not a completed 300-shot evaluation")
    if summary["failed_rollouts"] != 0 or summary["remaining_rollouts"] != 0:
        raise RuntimeError(f"Run {summary['run_id']} has failed or remaining rollouts")
    if summary["missing_reward_components"] or summary["termination_reasons"] != {"ENV_DONE": 300}:
        raise RuntimeError(f"Run {summary['run_id']} lacks 300 native rewards and ENV_DONE endings")
    indices = [row["test_index"] for row in rows]
    if set(indices) != set(metadata) or len(set(indices)) != 300:
        raise RuntimeError(f"Run {summary['run_id']} has a test-index coverage mismatch")
    for row in rows:
        if row["phase"] != metadata[row["test_index"]]["phase"]:
            raise RuntimeError(f"Run {summary['run_id']} phase mismatch at {row['test_index']}")


def cluster_comparison(left: list[dict], right: list[dict], metadata: dict[int, dict],
                       *, phase: str = "regular", samples: int = 10_000) -> dict:
    left_scores = {row["test_index"]: row["reward"] for row in left}
    right_scores = {row["test_index"]: row["reward"] for row in right}
    by_rack = defaultdict(list)
    for index, record in metadata.items():
        if record["phase"] == phase:
            by_rack[record["rack_seed"]].append(left_scores[index] - right_scores[index])
    seeds = sorted(by_rack)
    rng = random.Random(20261126)
    bootstrap = []
    for _ in range(samples):
        chosen = rng.choices(seeds, k=len(seeds))
        values = [difference for seed in chosen for difference in by_rack[seed]]
        bootstrap.append(mean(values))
    bootstrap.sort()
    all_values = [difference for values in by_rack.values() for difference in values]
    return {
        "phase": phase,
        "paired_shots": len(all_values),
        "rack_clusters": len(seeds),
        "mean_reward_difference": round(mean(all_values), 6),
        "rack_cluster_bootstrap_95_percent_interval": [
            round(bootstrap[int(samples * .025)], 6),
            round(bootstrap[int(samples * .975) - 1], 6),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_run_id", help="Exact v4 checkpoint's full 300-shot evaluation")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    metadata = load_metadata()
    client = Client()
    output = {}
    results = {}
    for label, run_id in (("step100", args.eval_run_id), ("step49", STEP49), ("step25", STEP25)):
        summary, rows = read_run(client, run_id, args.workers)
        validate_run(summary, rows, metadata)
        if label == "step100" and summary["bench_id"] != EXPECTED_BENCH:
            raise RuntimeError(f"Candidate used unexpected spec: {summary['bench_id']}")
        if label == "step100" and summary["parent_checkpoint_id"] != EXPECTED_CHECKPOINT:
            raise RuntimeError("Candidate did not use the exact committed step-100 checkpoint")
        run = client.evals.runs.retrieve(run_id)
        if run.base_model_slug != EXPECTED_MODEL:
            raise RuntimeError(f"Run {run_id} used unexpected model {run.base_model_slug}")
        results[label] = rows
        eight_only = [row for row in rows if metadata[row["test_index"]]["eight_only"]]
        output[label] = {
            "summary": summary,
            "eight_only_endgames": {
                "n": len(eight_only),
                "mean_reward": round(mean(row["reward"] for row in eight_only), 6),
                "rewards_by_test_index": {str(row["test_index"]): row["reward"] for row in eight_only},
                "reward_kinds": dict(Counter(row["details"].get("reward_kind", "unknown")
                                              for row in eight_only)),
            },
        }
    output["comparisons"] = {}
    for other in ("step25", "step49"):
        candidate, prior = results["step100"], results[other]
        output["comparisons"][f"step100_minus_{other}"] = {
            "all": paired_comparison(args.eval_run_id, candidate,
                                     output[other]["summary"]["run_id"], prior),
            "regular": paired_comparison(args.eval_run_id, candidate,
                                         output[other]["summary"]["run_id"], prior,
                                         "regular"),
            "break": paired_comparison(args.eval_run_id, candidate,
                                       output[other]["summary"]["run_id"], prior,
                                       "break"),
            "regular_rack_cluster": cluster_comparison(candidate, prior, metadata),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
