"""Native full-game runner for an explicitly named hard-state repeat."""

from __future__ import annotations

import argparse
import json
import sys

from trajectory import Client

from search_guided_hard_v1.dataset import STATES, load_selected_state
from search_guided_hard_v1.spec import REPEATS
from search_guided_v1.harness import (ActorTruncation, REWARD_NAME,
                                      _policy_reply, play_game)


def run(state_id: int, repeat_id: int, split: str) -> None:
    if (split not in ("train", "test") or not 0 <= state_id < STATES or
            not 0 <= repeat_id < REPEATS or
            (split == "train" and repeat_id != 0)):
        raise ValueError("Hard-state task identity is outside the frozen manifest")
    client = Client()
    tid = client.trajectories.create().tid
    closed = False
    try:
        state = load_selected_state(state_id, split)
        score, summary = play_game(
            state, lambda game, shot: _policy_reply(client, tid, game, shot))
        summary["hard_repeat_id"] = repeat_id
        summary["hard_source_split"] = "train"
        summary["hard_source_pilot_id"] = state["source_pilot_id"]
        summary["hard_source_id"] = state["source_id"]
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=score, min_value=0, max_value=1,
            weight=1, explanation=json.dumps(summary, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        closed = True
    except ActorTruncation:
        client.trajectories.complete(tid, termination_reason="TRUNCATION")
        closed = True
    except Exception as exc:
        print(json.dumps({"hard_state_calibration_error": type(exc).__name__,
                          "message": str(exc)}, separators=(",", ":")),
              file=sys.stderr)
        if not closed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-id", type=int, required=True)
    parser.add_argument("--repeat-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    args = parser.parse_args()
    run(args.state_id, args.repeat_id, args.split)


if __name__ == "__main__":
    main()
