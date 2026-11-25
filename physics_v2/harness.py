"""Managed Trajectory entrypoint for continuous 8-ball shot actions."""

import argparse
import json

from trajectory import Client

from engine import Action, load_task, render_prompt, score


def run(task_id: int) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    try:
        task = load_task(task_id)
        response = client.chat.completions.create(
            model="policy",
            messages=[{"role": "user", "content": render_prompt(task)}],
            x_trajectory_id=tid,
        )
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            return
        try:
            action = Action.parse(choice.message.content or "", task)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            reward = 0.0
        else:
            reward, _ = score(task, action)
        client.trajectories.log_reward(tid, name="physics_shot_reward", value=reward)
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
    except Exception:
        client.trajectories.complete(tid, termination_reason="ERROR")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    run(parser.parse_args().task_id)
