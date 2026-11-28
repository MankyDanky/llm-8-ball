"""One full guarded game with an unrestricted one-shot Qwen actor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Callable

from trajectory import Client

from decision_v10.opponent import GuardedSearchOpponent
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v11.opponent import MeteredFrozenOpponent
from league_v4.harness import observation
from league_v4.opponents import Reply
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game
from search_guided_promotion_v1.openings import load_opening


VERSION = "search-guided-promotion-v1"
REWARD_NAME = "search_guided_promotion_game"
MAX_SHOTS = 80
SEARCH_SIMULATIONS = 24
POLICY_TURN_TOKEN_CAP = 1024
ActorReply = Callable[[list[dict[str, str]]], tuple[str, object | None]]
FixedReply = Callable[[dict, str], Reply | str]


class TruncatedActor(RuntimeError):
    pass


class TruncatedFixed(RuntimeError):
    pass


class ShotCap(RuntimeError):
    pass


def _guarded() -> None:
    globals_ = Game.play.__globals__
    if (getattr(globals_.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(globals_.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Promotion gate requires guarded playable physics")


def _digest(value: object) -> str:
    packed = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def _usage_number(usage: object, name: str) -> int:
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return value if type(value) is int and value >= 0 else 0


def _start_game(opening: dict) -> Game:
    game = Game(shot_spec="v3")
    game.balls = [ball.copy() for ball in opening["balls"]]
    game.phase = "regular" if opening["kind"] == "post" else "break"
    game.placement = "none" if opening["kind"] == "post" else "behind_line"
    game.groups = ["open", "open"]
    game.turn = 0
    game.winner = None
    game.history = []
    game.last = None
    game.rack_seed = opening["seed"]
    return game


def _state_stamp(game: Game) -> str:
    return _digest({"balls": game.balls, "phase": game.phase,
                    "placement": game.placement, "groups": game.groups,
                    "turn": game.turn, "winner": game.winner,
                    "history_length": len(game.history)})


def _reply_text(reply: Reply | str) -> str:
    if isinstance(reply, Reply):
        if reply.finish_reason in ("length", "max_tokens"):
            raise TruncatedFixed("Frozen opponent exhausted output tokens")
        if reply.finish_reason not in (None, "stop"):
            raise RuntimeError("Frozen opponent response was incomplete")
        return reply.raw
    if isinstance(reply, str):
        return reply
    raise TypeError("Fixed opponent reply is not text")


def play_game(stage: str, kind: str, seed: int, opponent: str, actor_seat: int,
              actor_reply: ActorReply,
              fixed_reply: FixedReply | None = None) -> tuple[float, dict]:
    """Pure game loop used by managed workers and exact native replay."""
    if opponent not in ("step49", "search24") or \
            type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Invalid opponent or actor seat")
    if (opponent == "step49") != (fixed_reply is not None):
        raise ValueError("Step49 alone requires a fixed model reply callback")
    _guarded()
    opening = load_opening(stage, kind, seed)
    game = _start_game(opening)
    search = GuardedSearchOpponent(SEARCH_SIMULATIONS) if opponent == "search24" else None
    moves: list[dict] = []
    actor_calls = fixed_calls = search_calls = 0
    prompt_tokens = completion_tokens = 0
    invalid: str | None = None
    ending: str | None = None
    for shot_index in range(MAX_SHOTS):
        shooter = game.turn
        task = game.task()
        text = observation(game, shot_index)
        move = {"player": shooter, "shot_index": shot_index,
                "before_sha256": _state_stamp(game)}
        if shooter == actor_seat:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": text}]
            raw, usage = actor_reply(messages)
            if not isinstance(raw, str):
                raise RuntimeError("Actor reply is not text")
            actor_calls += 1
            if usage is not None:
                prompt_tokens += _usage_number(usage, "prompt_tokens")
                completion_tokens += _usage_number(usage, "completion_tokens")
            move["source"] = "actor"
        elif opponent == "search24":
            assert search is not None
            raw = search(task, text)
            search_calls += 1
            move["source"] = "search24"
        else:
            assert fixed_reply is not None
            raw = _reply_text(fixed_reply(task, text))
            fixed_calls += 1
            move["source"] = "step49"
        move["raw_sha256"] = _digest(raw)
        try:
            parsed = parse_shot(raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            if move["source"] == "search24":
                raise RuntimeError("Private search24 returned an invalid shot") from exc
            game.winner = 1 - shooter
            invalid = str(exc)
            ending = "invalid_actor_shot" if shooter == actor_seat else "invalid_fixed_shot"
            move["invalid"] = invalid
            move["after_sha256"] = _state_stamp(game)
            moves.append(move)
            break
        action = {key: value for key, value in parsed.payload.items()
                  if key != "intent"}
        game.play(json.dumps(action, separators=(",", ":")), include_animation=False)
        move["action_sha256"] = _digest(game.history[-1]["action"])
        move["event_sha256"] = _digest(game.history[-1])
        move["after_sha256"] = _state_stamp(game)
        moves.append(move)
        if game.winner is not None:
            ending = "eight_ball"
            break
    if game.winner is None or ending is None:
        raise ShotCap(f"No winner by {MAX_SHOTS} shots")
    history = game.history
    terminal = None
    if ending == "eight_ball":
        last = history[-1]
        terminal = {"player": last["player"], "phase_before": last["phase_before"],
                    "foul": last["foul"], "scratch": last["scratch"],
                    "early_eight": (last["phase_before"] != "break" and
                                    "8" not in last["legal_targets_before"]),
                    "called_eight": last["action"].get("call_ball") == "8",
                    "pocketed": last["pocketed"]}
    summary = {
        "version": VERSION, "stage": stage, "kind": kind, "seed": seed,
        "opponent": opponent, "actor_seat": actor_seat,
        "opening": opening["opening"],
        "opening_sha256": opening["state_sha256"],
        "geometry_sha256": opening["geometry_sha256"],
        "search_simulations": SEARCH_SIMULATIONS if opponent == "search24" else 0,
        "winner": game.winner, "ending": ending, "invalid": invalid,
        "shots": len(history), "attempts": len(moves), "moves": moves,
        "history": history, "groups": game.groups,
        "terminal_shot": terminal,
        "actor_calls": actor_calls, "fixed_calls": fixed_calls,
        "search_calls": search_calls,
        "actor_prompt_tokens_reported": prompt_tokens,
        "actor_completion_tokens_reported": completion_tokens,
        "actor_fouls": sum(row["foul"] for row in history
                           if row["player"] == actor_seat),
        "opponent_fouls": sum(row["foul"] for row in history
                              if row["player"] != actor_seat),
        "actor_called_pots": sum(row["called_pot"] for row in history
                                 if row["player"] == actor_seat),
        "opponent_called_pots": sum(row["called_pot"] for row in history
                                    if row["player"] != actor_seat),
        "final_state_sha256": _state_stamp(game),
    }
    return float(game.winner == actor_seat), summary


def _policy_reply(client: Client, tid: str,
                  messages: list[dict[str, str]]) -> tuple[str, object | None]:
    response = client.chat.completions.create(
        model="policy", x_trajectory_id=tid,
        messages=messages, max_tokens=POLICY_TURN_TOKEN_CAP)
    if len(response.choices) != 1:
        raise RuntimeError("Actor response must have exactly one choice")
    choice = response.choices[0]
    if choice.finish_reason in ("length", "max_tokens"):
        raise TruncatedActor("Actor output reached token limit")
    if choice.finish_reason not in (None, "stop") or \
            not isinstance(choice.message.content, str):
        raise RuntimeError("Actor response was incomplete")
    return choice.message.content, response.usage


def run(stage: str, kind: str, seed: int, opponent: str, actor_seat: int) -> None:
    if opponent == "step49" and not os.environ.get(SECRET_NAME):
        raise ValueError(f"Missing fixed opponent secret {SECRET_NAME}")
    client = Client()
    tid = client.trajectories.create().tid
    fixed: MeteredFrozenOpponent | None = None
    actor_closed = False
    try:
        if opponent == "step49":
            fixed = MeteredFrozenOpponent(STEP49_DEPLOYMENT_ID,
                                          os.environ[SECRET_NAME])
        score, summary = play_game(
            stage, kind, seed, opponent, actor_seat,
            lambda messages: _policy_reply(client, tid, messages),
            fixed if fixed is not None else None)
        summary["actor_trajectory_id"] = tid
        summary["fixed_trajectory_id"] = fixed.tid if fixed is not None else None
        if fixed is not None:
            summary["fixed_usage"] = fixed.metrics()
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=score, min_value=0, max_value=1,
            weight=1, explanation=json.dumps(summary, separators=(",", ":")))
        if fixed is not None:
            fixed.close(success=True)
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        actor_closed = True
    except TruncatedActor:
        client.trajectories.complete(tid, termination_reason="TRUNCATION")
        actor_closed = True
    except Exception as exc:
        print(json.dumps({"promotion_gate_error": type(exc).__name__,
                          "message": str(exc)}, separators=(",", ":")), file=sys.stderr)
        if not actor_closed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise
    finally:
        if fixed is not None and not fixed.closed:
            fixed.close(success=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("dev", "confirm"), required=True)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--opponent", choices=("step49", "search24"), required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.stage, args.kind, args.seed, args.opponent, args.actor_seat)
