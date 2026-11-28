"""Compare the trained pool checkpoint with Claude and GPT on held-out shots.

Run: uv run python physics_v2_compare.py smoke|full|status|report
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from uuid import uuid4

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
TRAINING_STATE = ROOT / ".trajectory-physics-v2-state.json"
STATE = ROOT / ".trajectory-physics-v2-comparison.json"
OPPONENTS = {
    "claude": ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5"),
    "gpt": ("openai/gpt-6.1-sol", "GPT-6.1 Sol"),
}
OPPONENT_OPTIONS = {
    "reasoning_effort": "minimal",
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 1200,
    "temperature": 1.0,
    "top_p": 1.0,
}
QWEN_OPTIONS = {
    "reasoning_effort": "off",
    "max_output_tokens_per_turn": 256,
    "max_output_tokens_per_trajectory": 320,
    "temperature": 1.0,
    "top_p": 1.0,
}


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save(values: dict) -> None:
    STATE.write_text(json.dumps(values, indent=2) + "\n")


def run_status(client: Client, run_id: str) -> dict:
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    return {
        "run_id": run_id,
        "status": run.status,
        "model": run.base_model_slug,
        "reward_mean": run.reward_mean,
        "total": progress.total_rollouts,
        "terminal": progress.terminal_rollouts,
        "remaining": progress.remaining_rollouts,
        "scored": live.scored_rollouts if live else None,
        "failed": live.failed_rollouts if live else None,
    }


def paired_difference(left: dict[str, float], right: dict[str, float]) -> dict:
    shared = sorted(left.keys() & right.keys())
    differences = [left[key] - right[key] for key in shared]
    if not differences:
        return {"paired_tasks": 0}
    rng = random.Random(812)
    boots = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(3000))
    return {
        "paired_tasks": len(shared),
        "mean_reward_difference": sum(differences) / len(differences),
        "bootstrap_95pct_interval": [boots[75], boots[2924]],
        "higher_equal_lower": [sum(x > 0 for x in differences),
                               sum(x == 0 for x in differences),
                               sum(x < 0 for x in differences)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "full", "status", "report"])
    args = parser.parse_args()
    client = Client()
    links = PlatformLinks.from_client(client)
    training = read(TRAINING_STATE)
    bench_id = training["bench_id"]
    state = read(STATE)
    if state and state["bench_id"] != bench_id:
        raise RuntimeError("Saved comparison belongs to a different spec version")
    state.setdefault("bench_id", bench_id)

    if args.command in {"smoke", "full"}:
        models = {"qwen": ("Qwen/Qwen3.5-4B", "Trained Qwen 3.5 4B")} | OPPONENTS
        for name, (slug, display) in models.items():
            key = f"{args.command}_{name}_eval_id"
            if key in state:
                print(name, "already submitted:", state[key], links.evaluation(state[key]), flush=True)
                continue
            options = (QWEN_OPTIONS if name == "qwen" else OPPONENT_OPTIONS) | (
                {"val_num_tasks": 16} if args.command == "smoke" else {})
            kwargs = dict(
                bench_id=bench_id, base_model_slug=slug, task_split="test",
                options=options, display_name=f"8-ball {display} {args.command} comparison",
                idempotency_key=str(uuid4()),
            )
            if name == "qwen":
                kwargs["parent_checkpoint_id"] = training["checkpoint_id"]
            receipt = client.evals.create(**kwargs)
            state[key] = receipt.eval_run_id
            save(state)
            print(name, "submitted:", receipt.eval_run_id,
                  links.evaluation(receipt.eval_run_id), flush=True)
        return

    keys = ([key for key in state if key.endswith("_eval_id")]
            if args.command == "status" else
            ["full_qwen_eval_id", "full_claude_eval_id", "full_gpt_eval_id"])
    statuses = {key: run_status(client, state[key]) for key in keys if key in state}
    print(json.dumps(statuses, indent=2), flush=True)
    if args.command != "report":
        return
    if not all(key in statuses and statuses[key]["status"] == "completed" for key in keys):
        raise RuntimeError("Full comparison runs are not all complete")
    rewards = {
        key: {item.task_id: item.reward
              for item in client.evals.rewards.list_trajectory_rewards(state[key])}
        for key in keys
    }
    for key, values in rewards.items():
        print(key, "graded tasks:", len(values), "zero rewards:",
              sum(value == 0 for value in values.values()))
    for opponent in ("full_claude_eval_id", "full_gpt_eval_id"):
        print("Qwen minus", opponent, json.dumps(paired_difference(
            rewards["full_qwen_eval_id"], rewards[opponent]), indent=2))
    print("Claude minus GPT", json.dumps(paired_difference(
        rewards["full_claude_eval_id"], rewards["full_gpt_eval_id"]), indent=2))


if __name__ == "__main__":
    main()
