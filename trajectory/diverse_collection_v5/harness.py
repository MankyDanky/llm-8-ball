"""One managed policy response on a broad public table and v5 physical grade."""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from decision_v10.harness import game_from_state
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.selection import selected_state
from physics_v3.prompt import SYSTEM_PROMPT
from prompt_v14 import observation


POLICY_TURN_TOKEN_CAP = 1024
REWARD_NAME = "diverse_v5_broad_fullgame_hybrid"


def run(source: str, task_id: int, split: str, *, repeat_index: int = 0) -> None:
    if type(repeat_index) is not int or repeat_index < 0:
        raise ValueError("repeat_index must be nonnegative")
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        state = selected_state(source, task_id, split)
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
        if choice.finish_reason not in {None, "stop", "end_turn"}:
            raise RuntimeError(f"Unusable actor finish reason: {choice.finish_reason}")
        grade = grade_response(choice.message.content or "", state)
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=grade.reward,
            explanation=json.dumps({"source": source, "source_task_id": task_id,
                                    "split": split, "repeat_index": repeat_index,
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
    parser.add_argument("--source", choices=("v6", "v1"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--repeat-index", type=int, default=0)
    args = parser.parse_args()
    run(args.source, args.task_id, args.split, repeat_index=args.repeat_index)


if __name__ == "__main__":
    main()
