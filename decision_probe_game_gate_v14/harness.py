"""One full guarded game: a two-probe policy versus frozen one-shot step49."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable

from trajectory import Client

from decision_probe_v2_train.harness import ActorTruncation, collect_probe_dialogue
from decision_v10.dataset import state_fingerprint
from decision_v10.harness import _play_parsed
from decision_v11.constants import (POLICY_TURN_TOKEN_CAP, SECRET_NAME,
                                    STEP49_DEPLOYMENT_ID)
from decision_v11.harness import _normalize_fixed_reply
from decision_v11.opponent import MeteredFrozenOpponent, _usage_number
from decision_v12.probe import PROTOCOL_ID, _digest, _round_trip
from league_v4.harness import observation
from physics_v2.engine import validate_task
from physics_v3.schema import parse_shot
from play.server import Game

from decision_probe_game_gate_v14.openings import load_opening


MAX_SHOTS = 80
REWARD_NAME = "two_probe_full_game_v14"
VERSION = "two-probe-full-game-promotion-v14"


def _guarded() -> None:
    globals_ = Game.play.__globals__
    if (getattr(globals_.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(globals_.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Full-game gate requires guarded playable Game.play")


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


def probe_snapshot(game: Game) -> dict:
    """Exact field sequence from the current playable Game.probe_snapshot."""
    state = {
        "balls": [ball.copy() for ball in game.balls],
        "phase": game.phase,
        "placement": game.placement,
        "groups": list(game.groups),
        "turn": game.turn,
        "rack_seed": game.rack_seed,
        "shot_index": len(game.history),
    }
    state["state_sha256"] = state_fingerprint(state)
    return state


def _state_stamp(game: Game) -> str:
    state = probe_snapshot(game)
    return _digest(state)


def play_game(kind: str, seed: int, actor_seat: int,
              actor_reply: Callable[[list[dict[str, str]]], tuple[str, dict]],
              fixed_reply: Callable[[dict, str], object]) -> tuple[float, dict]:
    """Pure loop used identically for scripted tests and managed execution."""
    if type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Actor seat must be zero or one")
    _guarded()
    opening = load_opening(kind, seed)
    game = _start_game(opening)
    moves: list[dict] = []
    actor_calls: list[dict] = []
    actor_turns = 0
    fixed_calls = 0
    ending = "shot_limit"
    invalid: str | None = None
    for shot_number in range(MAX_SHOTS):
        shooter = game.turn
        task = game.task()
        validate_task(task)
        state_before = probe_snapshot(game)
        move = {"player": shooter, "shot_index": shot_number,
                "before_sha256": state_before["state_sha256"],
                "protocol": "two-probe" if shooter == actor_seat else "one-shot-step49"}
        if shooter == actor_seat:
            before = _state_stamp(game)
            session, raw, calls = collect_probe_dialogue(state_before, actor_reply)
            if session.original.task() != task or _state_stamp(game) != before:
                raise RuntimeError("Probes changed the live game state")
            actor_turns += 1
            actor_calls.extend(calls)
            move["probes"] = [
                {"raw": record.raw, "feedback": record.feedback,
                 "event_sha256": _digest(record.first_event)
                 if record.first_event else None}
                for record in session.records
            ]
        else:
            raw = _normalize_fixed_reply(fixed_reply(task, observation(game, shot_number)))
            fixed_calls += 1
        move["raw"] = raw
        move["raw_sha256"] = _digest(raw)
        try:
            parsed = parse_shot(raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            game.winner = 1 - shooter
            ending = "invalid_actor_shot" if shooter == actor_seat else "invalid_fixed_shot"
            invalid = str(exc)
            move["invalid"] = invalid
            moves.append(move)
            break
        event = _round_trip(_play_parsed(game, parsed))
        move["action_sha256"] = _digest(event["action"])
        move["event_sha256"] = _digest(event)
        move["after_sha256"] = probe_snapshot(game)["state_sha256"]
        moves.append(move)
        if game.winner is not None:
            ending = "eight_ball"
            break
    score = float(game.winner == actor_seat) if game.winner is not None else 0.5
    first = game.history[0] if game.history else None
    last = game.last or {}
    terminal = None
    if ending == "eight_ball":
        terminal = {
            "player": last["player"], "phase_before": last["phase_before"],
            "foul": last["foul"], "scratch": last["scratch"],
            "early_eight": last["phase_before"] != "break" and
                           "8" not in last["legal_targets_before"],
            "called_eight": last["action"].get("call_ball") == "8",
            "pocketed": last["pocketed"],
        }
    summary = {
        "version": VERSION, "protocol_id": PROTOCOL_ID,
        "kind": kind, "seed": seed, "actor_seat": actor_seat,
        "opening": opening["opening"],
        "opening_sha256": opening["state_sha256"],
        "geometry_sha256": opening["geometry_sha256"],
        "winner": game.winner, "ending": ending, "invalid": invalid,
        "shots": len(game.history), "attempts": len(moves),
        "groups": game.groups, "moves": moves,
        "first_shot_phase": first["phase_before"] if first else None,
        "first_shooter": first["player"] if first else None,
        "break_pocketed": first["pocketed"] if kind == "break" and first else [],
        "break_foul": first["foul"] if kind == "break" and first else None,
        "break_winner_after": first["winner_after"] if kind == "break" and first else None,
        "terminal_shot": terminal,
        "actor_fouls": sum(row["foul"] for row in game.history
                           if row["player"] == actor_seat),
        "fixed_fouls": sum(row["foul"] for row in game.history
                           if row["player"] != actor_seat),
        "actor_called_pots": sum(row["called_pot"] for row in game.history
                                 if row["player"] == actor_seat),
        "fixed_called_pots": sum(row["called_pot"] for row in game.history
                                 if row["player"] != actor_seat),
        "actor_turns": actor_turns,
        "actor_calls": len(actor_calls),
        "actor_prompt_tokens_reported": sum((c.get("prompt_tokens") or 0)
                                            for c in actor_calls),
        "actor_completion_tokens_reported": sum((c.get("completion_tokens") or 0)
                                                for c in actor_calls),
        "fixed_calls": fixed_calls,
        "final_state_sha256": probe_snapshot(game)["state_sha256"],
    }
    return score, summary


def _actor_call(client: Client, tid: str,
                messages: list[dict[str, str]]) -> tuple[str, dict]:
    start = time.perf_counter()
    response = client.chat.completions.create(
        model="policy", x_trajectory_id=tid, messages=messages,
        max_tokens=POLICY_TURN_TOKEN_CAP,
    )
    if len(response.choices) != 1:
        raise RuntimeError("Actor response must have exactly one choice")
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise ActorTruncation("Actor output reached its per-turn token cap")
    if choice.finish_reason not in (None, "stop") or \
            not isinstance(choice.message.content, str):
        raise RuntimeError("Actor response is incomplete")
    usage = getattr(response, "usage", None)
    return choice.message.content, {
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "prompt_tokens": _usage_number(usage, "prompt_tokens", "input_tokens"),
        "completion_tokens": _usage_number(usage, "completion_tokens", "output_tokens"),
    }


def run(kind: str, seed: int, actor_seat: int,
        *, deployment_id: str = STEP49_DEPLOYMENT_ID) -> None:
    if deployment_id != STEP49_DEPLOYMENT_ID:
        raise ValueError("Opponent must be the pinned step49 deployment")
    client = Client()
    tid = client.trajectories.create().tid
    fixed: MeteredFrozenOpponent | None = None
    completed = False
    fixed_closed = False
    try:
        key = os.environ.get(SECRET_NAME)
        if not key:
            raise ValueError(f"Missing frozen opponent secret {SECRET_NAME}")
        fixed = MeteredFrozenOpponent(deployment_id, key)
        score, summary = play_game(
            kind, seed, actor_seat,
            lambda messages: _actor_call(client, tid, messages), fixed)
        usage = fixed.metrics()
        if usage["calls"] != summary["fixed_calls"] or \
                summary["actor_calls"] != 3 * summary["actor_turns"]:
            raise RuntimeError("Model call accounting differs from game timeline")
        fixed.close(success=True)
        fixed_closed = True
        summary["actor_trajectory_id"] = tid
        summary["fixed_trajectory_id"] = fixed.tid
        summary["fixed_usage"] = usage
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=score, min_value=0,
            max_value=1, weight=1,
            explanation=json.dumps(summary, separators=(",", ":"), allow_nan=False),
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
        print(json.dumps({"promotion_game_error": type(exc).__name__,
                          "message": str(exc), "kind": kind, "seed": seed,
                          "seat": actor_seat}, separators=(",", ":")), file=sys.stderr)
        if fixed is not None and not fixed_closed:
            try:
                fixed.close(success=False)
            except Exception:
                pass
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    run(args.kind, args.seed, args.actor_seat, deployment_id=args.deployment_id)


if __name__ == "__main__":
    main()
