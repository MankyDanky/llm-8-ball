"""Trajectory managed task for one full-control 8-ball shot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajectory import Client

from physics_v2.engine import score, simulate
from physics_v3.prompt import SYSTEM_PROMPT, render_prompt
from physics_v3.schema import parse_shot
from physics_v3.tasks import load_task
from physics_v3.reward import grade_shot


TASKS_FILE = Path(__file__).with_name("tasks.jsonl")


def evaluate_response(raw: str, task: dict) -> tuple[float, dict]:
    """A local, deterministic version of the managed grader."""
    try:
        shot = parse_shot(raw, task)
    except (ValueError, KeyError, TypeError) as exc:
        return 0.0, {"invalid_action": str(exc), "schema_valid": False}
    system = simulate(task, shot.action)
    _, physics = score(task, shot.action, system)
    reward, details = grade_shot(task, shot, system, physics)
    return reward, {"schema_valid": True, "intent": shot.intent,
                    "action": shot.payload, **details}


def run(task_id: int, split: str) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        task = load_task(task_id, split, TASKS_FILE)
        response = client.chat.completions.create(
            model="policy",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_prompt(task)},
            ],
            x_trajectory_id=tid,
        )
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            completed = True
            return
        reward, details = evaluate_response(choice.message.content or "", task)
        client.trajectories.log_reward(
            tid, name="v3_shot_reward", value=reward,
            explanation=json.dumps(details, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    args = parser.parse_args()
    run(args.task_id, args.split)
