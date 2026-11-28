"""Full-game RL against private guarded search24 with the playable actor prompt.

The model chooses every shot for one seat with the unchanged league-v4
observation and unrestricted v3 action schema. Search is an opponent only:
its moves and candidate list are never shown to the actor before a shot.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game


VERSION = "search24-private-full-game-v1"
REWARD_NAME = "search_guided_v1_game_win"
SEARCH_SIMULATIONS = 24
MAX_SHOTS = 80
POLICY_TURN_TOKEN_CAP = 1024
ActorReply = Callable[[Game, int], tuple[str, object | None]]


class ActorTruncation(RuntimeError):
    """The model ran out of output tokens on a pool turn."""


class GameCap(RuntimeError):
    """A complete winner was not reached within the game allowance."""


def _guarded() -> None:
    globals_ = Game.play.__globals__
    if (getattr(globals_.get("simulate"), "__module__", None) !=
            "physics_v8.guard" or
            getattr(globals_.get("score"), "__module__", None) !=
            "physics_v8.guard"):
        raise RuntimeError("Search-guided RL requires guarded playable physics")


def _usage_number(usage: object, name: str) -> int:
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return value if type(value) is int and value >= 0 else 0


def play_game(state: dict, actor_reply: ActorReply) -> tuple[float, dict]:
    """Play a complete native game; invalid actor JSON is a scored forfeit."""
    _guarded()
    game = game_from_state(state)
    actor_seat = game.turn
    search = GuardedSearchOpponent(SEARCH_SIMULATIONS)
    invalid: str | None = None
    ending: str | None = None
    actor_calls = 0
    search_calls = 0
    actor_prompt_tokens = 0
    actor_completion_tokens = 0
    for offset in range(MAX_SHOTS):
        shooter = game.turn
        task = game.task()
        if shooter == actor_seat:
            raw, usage = actor_reply(game, state["shot_index"] + offset)
            actor_calls += 1
            if not isinstance(raw, str):
                raise RuntimeError("Actor reply is not text")
            if usage is not None:
                actor_prompt_tokens += _usage_number(usage, "prompt_tokens")
                actor_completion_tokens += _usage_number(usage, "completion_tokens")
        else:
            raw = search(task, observation(game, state["shot_index"] + offset))
            search_calls += 1
        try:
            parsed = parse_shot(raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            if shooter != actor_seat:
                raise RuntimeError("Private search24 returned an invalid shot") from exc
            game.winner = 1 - shooter
            invalid = str(exc)
            ending = "invalid_actor_shot"
            break
        game.play(json.dumps({key: value for key, value in parsed.payload.items()
                              if key != "intent"}, separators=(",", ":")),
                  include_animation=False)
        if game.winner is not None:
            ending = "eight_ball"
            break
    if game.winner is None:
        raise GameCap(f"{state['split']}:{state['id']} reached {MAX_SHOTS} shots")
    if ending not in ("eight_ball", "invalid_actor_shot"):
        raise AssertionError("Finished game has no native ending")
    history = game.history
    summary = {
        "version": VERSION,
        "task_id": state["id"], "split": state["split"],
        "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "actor_seat": actor_seat,
        "search_simulations": SEARCH_SIMULATIONS,
        "winner": game.winner, "ending": ending,
        "invalid_action": invalid,
        "shots": len(history), "actor_calls": actor_calls,
        "search_calls": search_calls,
        "actor_prompt_tokens_reported": actor_prompt_tokens,
        "actor_completion_tokens_reported": actor_completion_tokens,
        "groups": game.groups,
        "actor_fouls": sum(row["foul"] for row in history
                           if row["player"] == actor_seat),
        "search_fouls": sum(row["foul"] for row in history
                            if row["player"] != actor_seat),
        "actor_called_pots": sum(row["called_pot"] for row in history
                                  if row["player"] == actor_seat),
        "search_called_pots": sum(row["called_pot"] for row in history
                                   if row["player"] != actor_seat),
        "history": history,
    }
    return float(game.winner == actor_seat), summary


def _policy_reply(client: Client, tid: str, game: Game,
                  shot_number: int) -> tuple[str, object | None]:
    response = client.chat.completions.create(
        model="policy", x_trajectory_id=tid,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation(game, shot_number)},
        ],
        max_tokens=POLICY_TURN_TOKEN_CAP,
    )
    if len(response.choices) != 1:
        raise RuntimeError("Actor response must have one choice")
    choice = response.choices[0]
    if choice.finish_reason in ("length", "max_tokens"):
        raise ActorTruncation("Actor turn exhausted output tokens")
    if choice.finish_reason not in (None, "stop") or \
            not isinstance(choice.message.content, str):
        raise RuntimeError("Actor reply was incomplete or non-text")
    return choice.message.content, response.usage


def run(task_id: int, split: str) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    closed = False
    try:
        state = load_pilot_state(task_id, split)
        score, summary = play_game(
            state, lambda game, shot: _policy_reply(client, tid, game, shot))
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
        print(json.dumps({"search_guided_error": type(exc).__name__,
                          "message": str(exc)}, separators=(",", ":")),
              file=sys.stderr)
        if not closed:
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
