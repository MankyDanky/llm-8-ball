"""Managed Trajectory task entrypoint."""

import argparse
from trajectory import Client

from grader import grade, load_task, prompt


def run(task_id: int) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    try:
        task = load_task(task_id)
        response = client.chat.completions.create(
            model="policy",
            messages=[{"role": "user", "content": prompt(task)}],
            x_trajectory_id=tid,
        )
        choice = response.choices[0]
        answer = choice.message.content or ""
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            return
        reward = grade(task, answer)
        client.trajectories.log_reward(tid, name="shot_value_ratio", value=reward)
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
    except Exception:
        client.trajectories.complete(tid, termination_reason="ERROR")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    run(parser.parse_args().task_id)
