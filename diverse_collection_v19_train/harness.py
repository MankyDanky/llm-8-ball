"""One managed full-control shot with exact live prompt and physical reward."""

from __future__ import annotations

import argparse
import json

from diverse_collection_v19_train.reward import grade_response
from diverse_collection_v18_signal.protocol import (POLICY_TURN_TOKEN_CAP,
                                                    messages, prompt_sha256)
from diverse_collection_v19_train.selection import MANIFEST_PATH, manifest, pinned_state


REWARD_NAME = "v19_broad_fixed_prompt_dual_continuation"


def run(profile: str, split: str, source: str, task_id: int,
        repeat_index: int) -> None:
    from trajectory import Client

    row = next((row for row in manifest()["rows"]
                if row["split"] == split and row["source"] == source and
                row["source_task_id"] == task_id), None)
    if row is None or type(repeat_index) is not int or not 0 <= repeat_index < row["repeats"]:
        raise ValueError("Task or weighted repeat is outside frozen v18 curriculum")
    state = pinned_state(split, source, task_id)
    client = Client()
    tid = client.trajectories.create().tid
    complete = False
    try:
        response = client.chat.completions.create(
            model="policy", messages=messages(state, profile),
            x_trajectory_id=tid, max_tokens=POLICY_TURN_TOKEN_CAP)
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            complete = True
            return
        if choice.finish_reason not in {None, "stop", "end_turn"}:
            raise RuntimeError(f"Unusable actor finish reason: {choice.finish_reason}")
        grade = grade_response(choice.message.content or "", state)
        import hashlib
        manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=grade.reward,
            explanation=json.dumps({"profile": profile, "split": split,
                                    "source": source, "source_task_id": task_id,
                                    "repeat_index": repeat_index,
                                    "scenario": state["scenario"],
                                    "state_sha256": state["state_sha256"],
                                    "prompt_sha256": prompt_sha256(state, profile),
                                    "manifest_sha256": manifest_sha,
                                    **grade.summary()},
                                   sort_keys=True, separators=(",", ":")))
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        complete = True
    except Exception:
        if not complete:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot-v14-4096",
                                              "step49-league-v4-4096"), required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--source", choices=("v6", "v1"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--repeat-index", type=int, default=0)
    args = parser.parse_args()
    run(args.profile, args.split, args.source, args.task_id, args.repeat_index)


if __name__ == "__main__":
    main()
