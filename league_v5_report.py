"""Audit v5 full-game evaluations and compare a prompt to the same v4 checkpoint.

Usage:
    uv run python league_v5_report.py evr_v5
    uv run python league_v5_report.py evr_v5 --against-v4 evr_v4
    uv run python league_v5_report.py evr_v5_after --against-v5 evr_v5_before

The paired comparison uses the same 40 held-out post-break rack states in both
seats. It verifies the model, checkpoint, inference settings, frozen opponent,
opening hashes, native reward components, and every trajectory ending. The
benchmark and runtime differ intentionally because the learner prompt changed.
"""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from league_v4_report import compare_runs, read_run
from league_v5.spec import SPEC_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="League v5 80-game evaluation ID")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--against-v4", help="Same-checkpoint league v4 evaluation ID")
    comparison.add_argument("--against-v5", help="Earlier same-checkpoint league v5 evaluation ID")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    if args.workers < 1 or args.bootstrap_samples < 1:
        parser.error("workers and bootstrap samples must be positive")
    client = Client()
    candidate = read_run(
        client, args.run_id, workers=args.workers,
        bootstrap_samples=args.bootstrap_samples,
        spec_name=SPEC_NAME, task_namespace="league_v5",
    )
    output: dict = {"v5": candidate.summary}
    if args.against_v4:
        baseline = read_run(
            client, args.against_v4, workers=args.workers,
            bootstrap_samples=args.bootstrap_samples,
        )
        output["v4"] = baseline.summary
        output["paired_prompt_comparison"] = compare_runs(
            baseline, candidate, bootstrap_samples=args.bootstrap_samples,
            allow_prompt_ablation=True,
        )
    elif args.against_v5:
        baseline = read_run(
            client, args.against_v5, workers=args.workers,
            bootstrap_samples=args.bootstrap_samples,
            spec_name=SPEC_NAME, task_namespace="league_v5",
        )
        output["v5_before"] = baseline.summary
        output["paired_prompt_comparison"] = compare_runs(
            baseline, candidate, bootstrap_samples=args.bootstrap_samples,
            allow_prompt_ablation=True,
        )
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
