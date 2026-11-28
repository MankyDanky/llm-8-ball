"""Opt-in local two-probe calibration against the pinned Qwen deployment.

Plan is wholly offline. Submit alone invokes paid Trajectory deployment calls.
It stages the guarded playable runtime in a temporary directory; it does not
upload a spec, create a training run, or change the live pool interface.

    uv run python decision_probe_v1.py plan --states 1 --repeats 1
    uv run python decision_probe_v1.py submit --task-id 0 --split test \
        --repeats 1 --output decision_probe_v1_smoke_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from decision_v12.packaging import stage_runtime
from decision_v12.probe import PROTOCOL_ID


ROOT = Path(__file__).resolve().parent
PROBES = 2
FROZEN_SHOT_CAP = 79
# Planning assumptions from prior step-49 calibration. Actual billed tokens and
# request latency are reported by submit; this is an estimate, not a budget gate.
NOMINAL_FROZEN_SHOTS_PER_FINISHED_GAME = 15.0
NOMINAL_ACTOR_INPUT_TOKENS_PER_CALL = 2200
NOMINAL_ACTOR_OUTPUT_TOKENS_PER_CALL = 200
NOMINAL_FROZEN_INPUT_TOKENS_PER_CALL = 1163
NOMINAL_FROZEN_OUTPUT_TOKENS_PER_CALL = 91
INPUT_USD_PER_MILLION = 0.432
OUTPUT_USD_PER_MILLION = 1.2864


def plan(*, states: int, repeats: int) -> dict:
    if not 1 <= states <= 15 or not 1 <= repeats <= 8:
        raise ValueError("states must be 1..15 and repeats 1..8")
    rollouts = states * repeats
    actor_calls = 3 * rollouts
    calibration_frozen = round(2 * NOMINAL_FROZEN_SHOTS_PER_FINISHED_GAME *
                               rollouts)
    prospective_training_frozen = round(
        NOMINAL_FROZEN_SHOTS_PER_FINISHED_GAME * rollouts)
    prompt = actor_calls * NOMINAL_ACTOR_INPUT_TOKENS_PER_CALL + \
        calibration_frozen * NOMINAL_FROZEN_INPUT_TOKENS_PER_CALL
    output = actor_calls * NOMINAL_ACTOR_OUTPUT_TOKENS_PER_CALL + \
        calibration_frozen * NOMINAL_FROZEN_OUTPUT_TOKENS_PER_CALL
    dollars = (prompt * INPUT_USD_PER_MILLION +
               output * OUTPUT_USD_PER_MILLION) / 1_000_000
    return {
        "kind": "offline_estimate_only",
        "protocol_id": PROTOCOL_ID,
        "states": states, "repeats_per_state": repeats,
        "rollouts": rollouts,
        "probes_per_rollout": PROBES,
        "actor_deployment_calls": actor_calls,
        "calibration_frozen_games_per_rollout": 2,
        "nominal_calibration_frozen_calls": calibration_frozen,
        "hard_max_calibration_frozen_calls":
            2 * FROZEN_SHOT_CAP * rollouts,
        "nominal_total_deployment_calls": actor_calls + calibration_frozen,
        "prospective_training_frozen_games_per_rollout": 1,
        "nominal_prospective_training_frozen_calls":
            prospective_training_frozen,
        "nominal_deployment_token_cost_usd": round(dollars, 4),
        "threefold_deployment_token_allowance_usd": round(3 * dollars, 4),
        "cost_assumptions": {
            "actor_prompt_tokens_per_call": NOMINAL_ACTOR_INPUT_TOKENS_PER_CALL,
            "actor_completion_tokens_per_call": NOMINAL_ACTOR_OUTPUT_TOKENS_PER_CALL,
            "frozen_prompt_tokens_per_call": NOMINAL_FROZEN_INPUT_TOKENS_PER_CALL,
            "frozen_completion_tokens_per_call": NOMINAL_FROZEN_OUTPUT_TOKENS_PER_CALL,
            "input_usd_per_million": INPUT_USD_PER_MILLION,
            "output_usd_per_million": OUTPUT_USD_PER_MILLION,
            "frozen_shots_per_game": NOMINAL_FROZEN_SHOTS_PER_FINISHED_GAME,
        },
        "note": ("Calibration grades first probe and final game, except when "
                 "the canonical actions match and the deterministic final "
                 "continuation is reused. Two completed paid smokes used 25 "
                 "and 34 frozen calls with roughly $0.019 and $0.024 of "
                 "catalog token charges per case. A future training harness "
                 "would grade only final. Managed eval compute, posted "
                 "billing variance, and deployment latency are separate.")}


def submit(*, task_id: int, split: str, repeats: int, output: Path) -> None:
    if type(task_id) is not int or not 0 <= task_id < (75 if split == "test" else 750):
        raise ValueError("Task ID outside the pinned pilot split")
    if split not in {"train", "test"} or not 1 <= repeats <= 8:
        raise ValueError("Split or repeats are invalid")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite calibration report {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    claim = output.with_name(output.name + ".claim")
    # Never silently retry a possibly paid submission after interruption.
    with claim.open("x") as handle:
        json.dump({"task_id": task_id, "split": split,
                   "repeats": repeats, "report": str(output)}, handle)
        handle.write("\n")
    with tempfile.TemporaryDirectory(prefix="pool-probe-v1-") as directory:
        root = stage_runtime(directory)
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{root}:{root / 'physics_v2'}"
        env["NUMBA_CPU_NAME"] = "generic"
        env["NUMBA_CACHE_DIR"] = str(root / ".numba_cache")
        subprocess.run(
            [sys.executable, "-u", "-m", "decision_v12.probe_worker",
             "--task-id", str(task_id), "--split", split,
             "--repeats", str(repeats), "--output", str(output)],
            cwd=root, env=env, check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preview = sub.add_parser("plan", help="Print a local call and token-cost estimate")
    preview.add_argument("--states", type=int, default=15)
    preview.add_argument("--repeats", type=int, default=8)
    run = sub.add_parser("submit", help="Run paid deployment calibration")
    run.add_argument("--task-id", type=int, required=True)
    run.add_argument("--split", choices=("train", "test"), default="test")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(states=args.states, repeats=args.repeats),
                         indent=2))
    else:
        submit(task_id=args.task_id, split=args.split,
               repeats=args.repeats, output=args.output)


if __name__ == "__main__":
    main()
