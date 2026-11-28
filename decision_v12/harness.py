"""One full-control actor shot, then exact frozen step-49 play to a winner.

This is an offline prototype. Imports and local evaluation do not create a
Trajectory resource. The managed entrypoint follows the v11 trajectory and
failure contract with a denser first-shot reward.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import _play_parsed, game_from_state
from decision_v11.constants import (MAX_FOLLOWUP_SHOTS, POLICY_TURN_TOKEN_CAP,
                                    SECRET_NAME, STEP49_DEPLOYMENT_ID)
from decision_v11.harness import (ContinuationLimitExceeded, DecisionResult,
                                  continue_game)
from decision_v11.opponent import MeteredFrozenOpponent
from decision_v12.reward import first_shot_quality, score_decision
from league_v4.harness import observation
from physics_v2.engine import validate_task
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot


REWARD_NAME = "decision_v12_dense_frozen_continuation"


def evaluate_response(raw: str, state: dict, *, policy,
                      max_followup_shots: int = MAX_FOLLOWUP_SHOTS) -> DecisionResult:
    """Grade one actor decision and an otherwise unchanged full game."""
    game = game_from_state(state)
    actor_seat = game.turn
    identity = {"task_id": state["id"], "split": state["split"],
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "actor_seat": actor_seat}
    validate_task(game.task())
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError) as exc:
        return DecisionResult(**identity, schema_valid=False,
                              termination_reason="ENV_DONE", reward=0.0,
                              winner=1 - actor_seat, first_event=None,
                              followup_shots=0, continuation_outcome=0.0,
                              continuation_ending="invalid_actor_shot",
                              reward_details={"kind": "invalid_action"},
                              invalid_action=str(exc))

    # Preserve the first real playable transition. Read its successor before
    # the frozen model changes the table; that timing is the key v12 change.
    event = _play_parsed(game, parsed)
    quality, quality_details = first_shot_quality(state, game, event,
                                                  parsed.intent)
    continuation = continue_game(
        game, policy=policy, shot_index=state["shot_index"],
        max_followup_shots=max_followup_shots)
    outcome = float(continuation.winner == actor_seat)
    reward, details = score_decision(
        outcome=outcome, first_event=event, immediate_quality=quality,
        quality_details=quality_details)
    return DecisionResult(**identity, schema_valid=True,
                          termination_reason="ENV_DONE", reward=reward,
                          winner=continuation.winner, first_event=event,
                          followup_shots=continuation.shots,
                          continuation_outcome=outcome,
                          continuation_ending=continuation.ending,
                          reward_details=details,
                          followup_invalid_action=continuation.invalid_action)


def run(task_id: int, split: str,
        *, deployment_id: str = STEP49_DEPLOYMENT_ID) -> None:
    """Managed entrypoint: exactly one call uses model=policy."""
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed: MeteredFrozenOpponent | None = None
    fixed_closed = False
    try:
        if deployment_id != STEP49_DEPLOYMENT_ID:
            raise ValueError("Decision v12 requires the frozen step-49 deployment")
        state = load_pilot_state(task_id, split)
        opponent_key = os.environ.get(SECRET_NAME)
        if not opponent_key:
            raise ValueError(f"Frozen continuation requires {SECRET_NAME}")
        fixed = MeteredFrozenOpponent(deployment_id, opponent_key)
        game = game_from_state(state)
        response = client.chat.completions.create(
            model="policy",
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content":
                       observation(game, state["shot_index"])}],
            x_trajectory_id=tid,
            max_tokens=POLICY_TURN_TOKEN_CAP,
        )
        choice = response.choices[0]
        if choice.finish_reason in {"length", "max_tokens"}:
            fixed.close(success=True)
            fixed_closed = True
            client.trajectories.complete(tid, termination_reason="TRUNCATION")
            completed = True
            return
        if choice.finish_reason not in (None, "stop"):
            raise RuntimeError(f"Actor response ended with {choice.finish_reason!r}")
        result = evaluate_response(choice.message.content or "", state,
                                   policy=fixed)
        explanation = result.summary() | {
            "frozen_usage": fixed.metrics(),
            "frozen_invalid_forfeits": int(result.followup_invalid_action is not None),
            "continuation_cap_reached": False,
        }
        # Frozen calls have their own trajectory, which must close before the
        # actor's native reward becomes gradeable.
        fixed.close(success=True)
        fixed_closed = True
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=result.reward,
            explanation=json.dumps(explanation, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception as exc:
        print(json.dumps({
            "decision_v12_error": type(exc).__name__,
            "message": str(exc),
            "continuation_cap_reached": isinstance(exc, ContinuationLimitExceeded),
            "frozen_usage": fixed.metrics() if fixed is not None else None,
        }, separators=(",", ":")), file=sys.stderr)
        if fixed is not None and not fixed_closed:
            try:
                fixed.close(success=False)
            except Exception as close_exc:
                print(json.dumps({"decision_v12_frozen_close_error":
                                  str(close_exc)}, separators=(",", ":")),
                      file=sys.stderr)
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
