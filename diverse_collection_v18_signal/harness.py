"""One native actor shot on a pinned, exact-live prompt and physical table."""

from __future__ import annotations

import argparse
import json

from decision_v10.harness import game_from_state
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.selection import selected_state
from diverse_collection_v18_signal.manifest import (EXPECTED_MANIFEST_SHA256,
                                                    row_for)
from diverse_collection_v18_signal.protocol import (POLICY_TURN_TOKEN_CAP,
                                                    messages, prompt_sha256,
                                                    public_state_sha256)


REWARD_NAME = "v18_exact_live_fixed_prompt_hybrid"


def pinned_state(mode: str, split: str, source: str, task_id: int) -> dict:
    row = row_for(mode, split, source, task_id)
    state = selected_state(source, task_id, split)
    if (state["scenario"] != row["scenario"] or
            state["state_sha256"] != row["state_sha256"] or
            state["rack_seed"] != row["rack_seed"] or
            state["shot_index"] != row["shot_index"] or
            public_state_sha256(game_from_state(state)) != row["state_sha256"]):
        raise ValueError("V18 public source differs from pinned manifest")
    return state


def run(mode: str, profile: str, split: str, source: str, task_id: int) -> None:
    # Importing this module, building the spec, and planning make no paid call.
    from trajectory import Client

    state = pinned_state(mode, split, source, task_id)
    fixed_messages = messages(state, profile)
    fixed_prompt_sha = prompt_sha256(state, profile)
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        response = client.chat.completions.create(
            model="policy", messages=fixed_messages,
            x_trajectory_id=tid, max_tokens=POLICY_TURN_TOKEN_CAP,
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
            explanation=json.dumps({
                "mode": mode, "profile": profile, "split": split,
                "source": source, "source_task_id": task_id,
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "prompt_sha256": fixed_prompt_sha,
                "manifest_sha256": EXPECTED_MANIFEST_SHA256,
                **grade.summary(),
            }, sort_keys=True, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full1608", "fallback640"), required=True)
    parser.add_argument("--profile", choices=("pilot-v14-4096", "step49-league-v4-4096"),
                        required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--source", choices=("v6", "v1"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    args = parser.parse_args()
    run(args.mode, args.profile, args.split, args.source, args.task_id)


if __name__ == "__main__":
    main()
