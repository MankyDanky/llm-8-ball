"""Trajectory managed shot task on the expanded v4 state set.

All shot controls, prompts, physics, and reward are imported from v3 unchanged.
"""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from physics_v3.harness import evaluate_response
from physics_v3.prompt import SYSTEM_PROMPT, render_prompt
from physics_v4.tasks import load_task


def run(task_id: int, split: str) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        task = load_task(task_id, split)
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
