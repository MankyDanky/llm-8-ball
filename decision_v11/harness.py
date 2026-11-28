"""One trainable pool shot, then both seats played by frozen step 49.

The first shot and every continuation shot use the same guarded Game.play
transition as the playable interface. The fixed deployment has its own client
and trajectory; only the opening shot is attached to the trainable policy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Callable

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import _play_parsed, game_from_state
from decision_v10.reward import score_decision
from decision_v11.constants import (MAX_FOLLOWUP_SHOTS, POLICY_TURN_TOKEN_CAP,
                                    SECRET_NAME, STEP49_DEPLOYMENT_ID)
from decision_v11.opponent import MeteredFrozenOpponent
from league_v4.harness import observation
from league_v4.opponents import Reply
from physics_v2.engine import validate_task
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game


FixedPolicy = Callable[[dict, str], Reply | str]


class ContinuationLimitExceeded(RuntimeError):
    """The fixed deployment did not finish in the full-game shot allowance."""


class FrozenResponseError(RuntimeError):
    """The fixed deployment request ended without a usable complete answer."""


@dataclass(frozen=True)
class ContinuationResult:
    winner: int
    shots: int
    ending: str
    invalid_action: str | None = None


@dataclass(frozen=True)
class DecisionResult:
    task_id: int
    split: str
    scenario: str
    state_sha256: str
    actor_seat: int
    schema_valid: bool
    termination_reason: str
    reward: float
    winner: int
    first_event: dict | None
    followup_shots: int
    continuation_outcome: float
    continuation_ending: str
    reward_details: dict
    invalid_action: str | None = None
    followup_invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def _normalize_fixed_reply(reply: Reply | str) -> str:
    if isinstance(reply, str):
        return reply
    if not isinstance(reply, Reply):
        raise FrozenResponseError("Frozen deployment returned a non-chat response")
    if reply.finish_reason not in (None, "stop"):
        raise FrozenResponseError(
            f"Frozen deployment response ended with {reply.finish_reason!r}")
    if not isinstance(reply.raw, str):
        raise FrozenResponseError("Frozen deployment returned non-text content")
    return reply.raw


def continue_game(game: Game, *, policy: FixedPolicy, shot_index: int,
                  max_followup_shots: int = MAX_FOLLOWUP_SHOTS) -> ContinuationResult:
    """Use the frozen policy for every later turn, with the live v4 observation.

    A syntactically invalid frozen shot forfeits the side at the table, as in
    league_v4 full-game play. A failed request, incomplete reply, or physical
    transition error propagates to run() and marks the task ERROR. There is no
    search or alternate policy fallback.
    """
    if max_followup_shots < 0 or shot_index < 0:
        raise ValueError("Shot indices and follow-up cap must be nonnegative")
    if game.winner is not None:
        return ContinuationResult(game.winner, 0, "first_shot_eight_ball")
    for offset in range(max_followup_shots):
        shooter = game.turn
        task = game.task()
        # Parsing also validates the table. Check it first so a bad physical
        # successor cannot be misclassified as a frozen model forfeit.
        validate_task(task)
        user_text = observation(game, shot_index + 1 + offset)
        raw = _normalize_fixed_reply(policy(task, user_text))
        try:
            parsed = parse_shot(raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            game.winner = 1 - shooter
            return ContinuationResult(game.winner, offset + 1,
                                      "invalid_frozen_shot", str(exc))
        # Physical failures are not a model forfeit: they invalidate the grade.
        _play_parsed(game, parsed)
        if game.winner is not None:
            return ContinuationResult(game.winner, offset + 1, "eight_ball")
    raise ContinuationLimitExceeded(
        f"Frozen continuation reached {max_followup_shots} shots without "
        "a winner")


def evaluate_response(raw: str, state: dict, *, policy: FixedPolicy,
                      max_followup_shots: int = MAX_FOLLOWUP_SHOTS) -> DecisionResult:
    """Grade exactly the actor's opening decision after a finished continuation."""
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
    event = _play_parsed(game, parsed)
    continuation = continue_game(
        game, policy=policy, shot_index=state["shot_index"],
        max_followup_shots=max_followup_shots)
    outcome = float(continuation.winner == actor_seat)
    reward, details = score_decision(
        outcome=outcome, first_event=event,
        first_phase=state["phase"], intent=parsed.intent)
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
    """Managed Trajectory entrypoint; exactly one call uses model=policy."""
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed: MeteredFrozenOpponent | None = None
    fixed_closed = False
    try:
        if deployment_id != STEP49_DEPLOYMENT_ID:
            raise ValueError("Decision v11 requires the frozen step-49 deployment")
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
        # The result is not native-gradeable until the independent frozen
        # trajectory has closed successfully.
        fixed.close(success=True)
        fixed_closed = True
        client.trajectories.log_reward(
            tid, name="decision_v11_frozen_continuation", value=result.reward,
            explanation=json.dumps(explanation, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        completed = True
    except Exception as exc:
        print(json.dumps({
            "decision_v11_error": type(exc).__name__,
            "message": str(exc),
            "continuation_cap_reached": isinstance(exc, ContinuationLimitExceeded),
            "frozen_usage": fixed.metrics() if fixed is not None else None,
        }, separators=(",", ":")), file=sys.stderr)
        if fixed is not None and not fixed_closed:
            try:
                fixed.close(success=False)
            except Exception as close_exc:
                print(json.dumps({"decision_v11_frozen_close_error":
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
