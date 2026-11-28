"""One trainable 8-ball shot followed by bounded fixed-policy game play.

The actor receives the current playable league-v4 observation and returns the
unchanged v3 full-control JSON action. Only that one response is attached to
the Trajectory policy. The exact guarded Pooltool Game.play transition is
used for every shot, including the fixed continuation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Callable

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v10.opponent import GuardedSearchOpponent
from decision_v10.reward import score_decision
from league_v4.harness import observation
from league_v4.opponents import Reply
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import ParsedShot, parse_shot
from play.server import Game


FOLLOWUP_SHOT_CAP = 40
SEARCH_SIMULATIONS = 24
POLICY_TURN_TOKEN_CAP = 1024
FixedPolicy = Callable[[dict, str], Reply | str]


class ContinuationLimitExceeded(RuntimeError):
    """The fixed policy did not finish; this task cannot receive a true grade."""


@dataclass(frozen=True)
class DecisionResult:
    task_id: int
    split: str
    scenario: str
    state_sha256: str
    actor_seat: int
    schema_valid: bool
    termination_reason: str
    reward: float | None
    winner: int | None
    first_event: dict | None
    followup_shots: int
    continuation_outcome: float | None
    reward_details: dict
    invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def game_from_state(state: dict) -> Game:
    """Restore a complete pre-shot state into the same playable Game class."""
    game = Game(shot_spec="v3")
    game.balls = [ball.copy() for ball in state["balls"]]
    game.phase = state["phase"]
    game.placement = state["placement"]
    game.groups = list(state["groups"])
    game.turn = state["turn"]
    game.winner = None
    game.history = []
    game.last = None
    game.rack_seed = state["rack_seed"]
    return game


def _play_parsed(game: Game, parsed: ParsedShot) -> dict:
    action_json = json.dumps({key: value for key, value in parsed.payload.items()
                              if key != "intent"}, separators=(",", ":"))
    game.play(action_json, include_animation=False)
    return game.last.copy()


def _play_v3(game: Game, raw: str) -> dict:
    return _play_parsed(game, parse_shot(raw, game.task()))


def _fixed_reply(policy: FixedPolicy, task: dict) -> str:
    reply = policy(task, "")
    if isinstance(reply, str):
        return reply
    if not isinstance(reply, Reply) or reply.finish_reason in {"length", "max_tokens"}:
        raise RuntimeError("Fixed continuation returned an unusable response")
    return reply.raw


def continue_game(game: Game, *, policy: FixedPolicy | None = None,
                  max_followup_shots: int = FOLLOWUP_SHOT_CAP) -> tuple[int | None, int]:
    """Play both seats with one frozen search policy until winner or hard cap."""
    if max_followup_shots < 0:
        raise ValueError("Follow-up shot cap must be nonnegative")
    fixed = policy if policy is not None else GuardedSearchOpponent(SEARCH_SIMULATIONS)
    shots = 0
    while game.winner is None and shots < max_followup_shots:
        _play_v3(game, _fixed_reply(fixed, game.task()))
        shots += 1
    return game.winner, shots


def evaluate_response(raw: str, state: dict, *, policy: FixedPolicy | None = None,
                      max_followup_shots: int = FOLLOWUP_SHOT_CAP) -> DecisionResult:
    """Evaluate exactly one actor output, then run a non-trainable continuation.

    A cap raises an explicit harness error because it provides no trustworthy
    outcome and must not be confused with a bad actor shot. Malformed actor
    JSON is a scored zero, matching the playable game's invalid-shot forfeit.
    """
    game = game_from_state(state)
    actor_seat = game.turn
    identity = {"task_id": state["id"], "split": state["split"],
                "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "actor_seat": actor_seat}
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError) as exc:
        return DecisionResult(**identity, schema_valid=False,
                              termination_reason="ENV_DONE", reward=0.0,
                              winner=1 - actor_seat, first_event=None,
                              followup_shots=0, continuation_outcome=0.0,
                              reward_details={"kind": "invalid_action"},
                              invalid_action=str(exc))
    # Simulation failures are infrastructure/harness errors, never a scored
    # actor-invalid action. They propagate to run(), which records ERROR.
    event = _play_parsed(game, parsed)
    winner, followup_shots = continue_game(
        game, policy=policy, max_followup_shots=max_followup_shots)
    if winner is None:
        raise ContinuationLimitExceeded(
            f"Fixed continuation reached {max_followup_shots} shots "
            f"without a winner for {state['split']}:{state['id']}")
    outcome = float(winner == actor_seat)
    reward, details = score_decision(
        outcome=outcome, first_event=event,
        first_phase=state["phase"], intent=parsed.intent)
    return DecisionResult(**identity, schema_valid=True,
                          termination_reason="ENV_DONE", reward=reward,
                          winner=winner, first_event=event,
                          followup_shots=followup_shots,
                          continuation_outcome=outcome,
                          reward_details=details)


def run(task_id: int, split: str) -> None:
    """Trajectory runtime entrypoint; no cloud call occurs on import or locally."""
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    try:
        state = load_pilot_state(task_id, split)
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
        result = evaluate_response(choice.message.content or "", state)
        if result.reward is not None:
            client.trajectories.log_reward(
                tid, name="decision_v10_fixed_continuation", value=result.reward,
                explanation=json.dumps(result.summary(), separators=(",", ":")),
            )
        client.trajectories.complete(tid, termination_reason=result.termination_reason)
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
