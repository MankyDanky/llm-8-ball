"""Native Trajectory one-shot scorer for the fixed-prompt mining screen."""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from diverse_collection_v5.reward import grade_response
from diverse_collection_v18_mining.protocol import (MAX_OUTPUT_TOKENS,
                                                    PROFILES, shot_messages)
from diverse_collection_v18_mining.selection import pinned_state


REWARD_NAME = "diverse_v18_train_mining_hybrid"


def run(task_id: int, profile: str) -> None:
    if profile not in PROFILES:
        raise ValueError("Unknown exact-live parent profile")
    state = pinned_state(task_id)
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        response = client.chat.completions.create(
            model="policy", messages=shot_messages(state, profile),
            x_trajectory_id=tid, max_tokens=MAX_OUTPUT_TOKENS)
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            completed = True
            return
        if choice.finish_reason not in {None, "stop", "end_turn"}:
            raise RuntimeError(f"Unusable actor finish reason: {choice.finish_reason}")
        grade = grade_response(choice.message.content or "", state)
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=grade.reward,
            explanation=json.dumps({
                "source": "v6", "source_task_id": task_id,
                "split": "train", "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "profile": profile, **grade.summary()},
                separators=(",", ":")))
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    args = parser.parse_args()
    run(args.task_id, args.profile)


if __name__ == "__main__":
    main()
