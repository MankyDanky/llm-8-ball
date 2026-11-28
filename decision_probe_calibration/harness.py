"""Three managed actor turns, two guarded probes, and one graded final shot.

Every task has a unique pinned state ID and repeat ID. The actor sees only
immediate cloned-shot feedback before its final full-v3 decision. The frozen
step-49 model continues final and first-probe comparison games on a separate
trajectory. Only the final reward is the native managed evaluation score.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v11.constants import (POLICY_TURN_TOKEN_CAP, SECRET_NAME,
                                    STEP49_DEPLOYMENT_ID)
from decision_v11.opponent import MeteredFrozenOpponent, _usage_number
from decision_v12.probe import PROBE_COUNT, PROTOCOL_ID, ProbeSession


REWARD_NAME = "decision_probe_v2_final"


def _actor_call(client: Client, tid: str, messages: list[dict[str, str]]) -> tuple[str, dict]:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model="policy", messages=messages, x_trajectory_id=tid,
        max_tokens=POLICY_TURN_TOKEN_CAP,
    )
    elapsed = time.perf_counter() - start
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise ActorTruncation("Actor turn exhausted its token allowance")
    if choice.finish_reason not in (None, "stop"):
        raise RuntimeError(f"Actor response ended with {choice.finish_reason!r}")
    raw = choice.message.content
    if not isinstance(raw, str):
        raise RuntimeError("Actor response has no text content")
    usage = getattr(response, "usage", None)
    prompt = _usage_number(usage, "prompt_tokens", "input_tokens")
    output = _usage_number(usage, "completion_tokens", "output_tokens")
    return raw, {"elapsed_seconds": round(elapsed, 3),
                 "prompt_tokens": prompt, "completion_tokens": output}


class ActorTruncation(RuntimeError):
    """A managed policy turn ended before a complete action could be audited."""


def run(state_id: int, repeat_id: int, *, split: str = "test",
        deployment_id: str = STEP49_DEPLOYMENT_ID) -> None:
    if deployment_id != STEP49_DEPLOYMENT_ID:
        raise ValueError("Calibration requires the pinned step-49 deployment")
    if split not in {"train", "test"} or not 0 <= state_id < 15 or not 0 <= repeat_id < 8:
        raise ValueError("Calibration task identity is outside the manifest")
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed: MeteredFrozenOpponent | None = None
    fixed_closed = False
    start = time.perf_counter()
    try:
        state = load_pilot_state(state_id, split)
        session = ProbeSession(state)
        messages = session.initial_messages()
        actor_calls: list[dict] = []
        actor_move_start = time.perf_counter()
        for _ in range(PROBE_COUNT):
            raw, call = _actor_call(client, tid, messages)
            actor_calls.append(call)
            feedback = session.probe(raw)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             session.next_user_message(feedback)})
        final_raw, call = _actor_call(client, tid, messages)
        actor_calls.append(call)
        actor_move_elapsed_seconds = round(
            time.perf_counter() - actor_move_start, 3)
        opponent_key = os.environ.get(SECRET_NAME)
        if not opponent_key:
            raise ValueError(f"Frozen continuation requires {SECRET_NAME}")
        fixed = MeteredFrozenOpponent(deployment_id, opponent_key)
        result = session.finalize(final_raw, policy=fixed,
                                  grade_first_probe=True)
        final = result["final"]
        first = result["first_probe_counterfactual"]
        if (final["termination_reason"] != "ENV_DONE" or
                first["termination_reason"] != "ENV_DONE"):
            raise RuntimeError("Calibration requires two finished game grades")
        frozen_usage = fixed.metrics()
        expected_frozen_calls = final["followup_shots"] + (
            0 if result["first_probe_full_game_reused"] else
            first["followup_shots"])
        if frozen_usage["calls"] != expected_frozen_calls:
            raise AssertionError("Frozen deployment calls differ from both continuations")
        fixed.close(success=True)
        fixed_closed = True
        explanation = {
            "version": "decision-probe-v2-managed-calibration",
            "protocol_id": PROTOCOL_ID,
            "state_id": state_id, "repeat_id": repeat_id, "split": split,
            "scenario": state["scenario"],
            "state_sha256": state["state_sha256"],
            "actor_seat": state["turn"],
            "actor_trajectory_id": tid,
            "frozen_trajectory_id": fixed.tid,
            "probe_count": PROBE_COUNT,
            "probes": result["probes"],
            "final_raw": result["final_raw"],
            "final_raw_sha256": result["final_raw_sha256"],
            "final_action_sha256": result["final_action_sha256"],
            "final_event_sha256": result["final_event_sha256"],
            "final": final,
            "first_probe_full_game_reused":
                result["first_probe_full_game_reused"],
            "first_probe_counterfactual": first,
            "actor_calls": actor_calls,
            "actor_move_elapsed_seconds": actor_move_elapsed_seconds,
            "frozen_usage": frozen_usage,
            "wall_elapsed_seconds": round(time.perf_counter() - start, 3),
            "termination_reason": "ENV_DONE",
        }
        # The frozen trajectory must close before this native score exists.
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=final["reward"],
            explanation=json.dumps(explanation, separators=(",", ":"),
                                   allow_nan=False),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except ActorTruncation:
        if fixed is not None and not fixed_closed:
            fixed.close(success=False)
        client.trajectories.complete(tid, termination_reason="TRUNCATION")
        completed = True
        raise
    except Exception as exc:
        print(json.dumps({"managed_probe_error": type(exc).__name__,
                          "message": str(exc), "state_id": state_id,
                          "repeat_id": repeat_id,
                          "frozen_usage": fixed.metrics() if fixed else None},
                         separators=(",", ":")), file=sys.stderr)
        if fixed is not None and not fixed_closed:
            try:
                fixed.close(success=False)
            except Exception as close_exc:
                print(json.dumps({"frozen_close_error": str(close_exc)},
                                 separators=(",", ":")), file=sys.stderr)
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-id", type=int, required=True)
    parser.add_argument("--repeat-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    run(args.state_id, args.repeat_id, split=args.split,
        deployment_id=args.deployment_id)


if __name__ == "__main__":
    main()
