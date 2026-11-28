"""One native managed response per guarded, full-control pool task."""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from decision_v10.harness import game_from_state
from diverse_collection_v1.dataset import load_state
from diverse_collection_v1.reward import grade_response
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT


POLICY_TURN_TOKEN_CAP = 1024


def run(task_id: int, split: str) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        state = load_state(task_id, split)
        game = game_from_state(state)
        response = client.chat.completions.create(
            model="policy",
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": observation(game, state["shot_index"])}],
            x_trajectory_id=tid,
            max_tokens=POLICY_TURN_TOKEN_CAP,
        )
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            completed = True
            return
        grade = grade_response(choice.message.content or "", state)
        client.trajectories.log_reward(
            tid, name="diverse_v1_guarded_outcome", value=grade.reward,
            explanation=json.dumps({"task_id": task_id, "split": split,
                                    "scenario": state["scenario"],
                                    "state_sha256": state["state_sha256"],
                                    **grade.summary()}, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    args = parser.parse_args()
    run(args.task_id, args.split)


if __name__ == "__main__":
    main()
