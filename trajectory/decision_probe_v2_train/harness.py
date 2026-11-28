"""Three managed actor turns; exactly one final guarded game against step49.

The dialogue calls the same ProbeSession methods and order as playable
inference. Probes expose only immediate cloned physics. The unrestricted final
v3 action is graded once against frozen step49; there is no training-time
first-probe full-game counterfactual.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v11.constants import (POLICY_TURN_TOKEN_CAP, SECRET_NAME,
                                    STEP49_DEPLOYMENT_ID)
from decision_v11.harness import ContinuationLimitExceeded
from decision_v11.opponent import MeteredFrozenOpponent, _usage_number
from decision_v12.probe import PROBE_COUNT, PROTOCOL_ID, ProbeSession


REWARD_NAME = "decision_probe_v2_train_final"
VERSION = "decision-probe-v2-train-one-final-game"


class ActorTruncation(RuntimeError):
    """A policy answer exhausted its per-turn output budget."""


def _actor_call(client: Client, tid: str,
                messages: list[dict[str, str]]) -> tuple[str, dict]:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model="policy", messages=messages, x_trajectory_id=tid,
        max_tokens=POLICY_TURN_TOKEN_CAP,
    )
    elapsed = time.perf_counter() - start
    if len(response.choices) != 1:
        raise RuntimeError("Actor response must contain one choice")
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise ActorTruncation("Actor turn exhausted its token allowance")
    if choice.finish_reason not in (None, "stop"):
        raise RuntimeError(f"Actor response ended with {choice.finish_reason!r}")
    raw = choice.message.content
    if not isinstance(raw, str):
        raise RuntimeError("Actor response has no text content")
    usage = getattr(response, "usage", None)
    return raw, {
        "elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": _usage_number(usage, "prompt_tokens", "input_tokens"),
        "completion_tokens": _usage_number(usage, "completion_tokens", "output_tokens"),
    }


def collect_probe_dialogue(
    state: dict,
    ask: Callable[[list[dict[str, str]]], tuple[str, dict]],
) -> tuple[ProbeSession, str, list[dict]]:
    """Use the exact playable three-turn ProbeSession message sequence."""
    session = ProbeSession(state)
    messages = session.initial_messages()
    actor_calls: list[dict] = []
    for _ in range(PROBE_COUNT):
        raw, metrics = ask(messages)
        actor_calls.append(metrics)
        feedback = session.probe(raw)
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content":
                         session.next_user_message(feedback)})
    final_raw, metrics = ask(messages)
    actor_calls.append(metrics)
    if len(actor_calls) != 3 or len(session.records) != 2:
        raise AssertionError("Two probes and one final actor call are required")
    return session, final_raw, actor_calls


def grade_one_final_game(session: ProbeSession, final_raw: str, policy) -> dict:
    result = session.finalize(final_raw, policy=policy,
                              grade_first_probe=False)
    if (result["protocol_id"] != PROTOCOL_ID or result["probe_count"] != 2 or
            result["first_probe_counterfactual"] is not None or
            result["first_probe_full_game_reused"] is not False or
            result["final"]["termination_reason"] != "ENV_DONE"):
        raise RuntimeError("Two-probe final grade violated its one-game contract")
    return result


def run(task_id: int, split: str,
        *, deployment_id: str = STEP49_DEPLOYMENT_ID) -> None:
    if deployment_id != STEP49_DEPLOYMENT_ID:
        raise ValueError("Training requires the pinned step-49 deployment")
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed: MeteredFrozenOpponent | None = None
    fixed_closed = False
    start = time.perf_counter()
    try:
        state = load_pilot_state(task_id, split)
        actor_start = time.perf_counter()
        session, final_raw, actor_calls = collect_probe_dialogue(
            state, lambda messages: _actor_call(client, tid, messages))
        actor_elapsed = round(time.perf_counter() - actor_start, 3)
        opponent_key = os.environ.get(SECRET_NAME)
        if not opponent_key:
            raise ValueError(f"Frozen continuation requires {SECRET_NAME}")
        fixed = MeteredFrozenOpponent(deployment_id, opponent_key)
        result = grade_one_final_game(session, final_raw, fixed)
        final = result["final"]
        frozen_usage = fixed.metrics()
        if frozen_usage["calls"] != final["followup_shots"]:
            raise AssertionError("Frozen calls differ from the one final continuation")
        fixed.close(success=True)
        fixed_closed = True
        explanation = {
            "version": VERSION, "protocol_id": PROTOCOL_ID,
            "task_id": task_id, "split": split,
            "scenario": state["scenario"],
            "state_sha256": state["state_sha256"],
            "actor_seat": state["turn"],
            "actor_trajectory_id": tid,
            "frozen_trajectory_id": fixed.tid,
            "probe_count": PROBE_COUNT,
            "probes": result["probes"],
            "final_raw": final_raw,
            "final_raw_sha256": result["final_raw_sha256"],
            "final_action_sha256": result["final_action_sha256"],
            "final_event_sha256": result["final_event_sha256"],
            "final": final,
            "first_probe_full_game_reused": False,
            "first_probe_counterfactual": None,
            "actor_calls": actor_calls,
            "actor_move_elapsed_seconds": actor_elapsed,
            "frozen_usage": frozen_usage,
            "wall_elapsed_seconds": round(time.perf_counter() - start, 3),
        }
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
        print(json.dumps({"probe_train_error": type(exc).__name__,
                          "message": str(exc), "task_id": task_id,
                          "split": split,
                          "continuation_cap_reached":
                          isinstance(exc, ContinuationLimitExceeded),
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
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    run(args.task_id, args.split, deployment_id=args.deployment_id)


if __name__ == "__main__":
    main()
