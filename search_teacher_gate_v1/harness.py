"""Managed step-49 Qwen versus local guarded search on frozen paired racks."""

from __future__ import annotations

import argparse
import json

from trajectory import Client

from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game
from search_teacher_gate_v1.openings import load_opening


MAX_SHOTS = 80
SEARCH_SIMULATIONS = 24
REWARD_NAME = "search_teacher_match"


class TruncatedQwen(RuntimeError):
    """A token-limited model answer cannot be scored as a played pool shot."""


def _guarded() -> None:
    game_globals = Game.play.__globals__
    if (getattr(game_globals.get("simulate"), "__module__", None) !=
            "physics_v8.guard" or
            getattr(game_globals.get("score"), "__module__", None) !=
            "physics_v8.guard"):
        raise RuntimeError("Search gate requires the playable guarded physics")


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


def _qwen_reply(client: Client, tid: str, game: Game,
                shot_number: int) -> tuple[str, object]:
    response = client.chat.completions.create(
        model="policy", x_trajectory_id=tid,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation(game, shot_number)},
        ],
        temperature=0.0, top_p=1.0, max_tokens=1024,
    )
    if not response.choices:
        raise RuntimeError("Qwen response has no choice")
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise TruncatedQwen("Qwen output reached its token limit")
    if choice.finish_reason != "stop" or not choice.message.content:
        raise RuntimeError("Qwen response is incomplete or empty")
    return choice.message.content, response.usage


def play_game(kind: str, seed: int, qwen_seat: int,
              qwen_reply) -> tuple[float, dict]:
    """Pure game loop for local scripted checks and managed execution."""
    if qwen_seat not in (0, 1) or isinstance(qwen_seat, bool):
        raise ValueError("Qwen seat must be zero or one")
    _guarded()
    opening = load_opening(kind, seed)
    game = _start_game(opening)
    search = GuardedSearchOpponent(SEARCH_SIMULATIONS)
    ending = "shot_limit"
    invalid = None
    model_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    for shot_number in range(MAX_SHOTS):
        shooter = game.turn
        task = game.task()
        if shooter == qwen_seat:
            raw, usage = qwen_reply(game, shot_number)
            model_calls += 1
            if usage is not None:
                prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        else:
            raw = search(task, observation(game, shot_number))
        try:
            parsed = parse_shot(raw, task)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if shooter != qwen_seat:
                raise RuntimeError("Guarded search produced an invalid shot") from exc
            game.winner = 1 - shooter
            ending = "invalid_qwen_shot"
            invalid = str(exc)
            break
        game.play(json.dumps({key: value for key, value in parsed.payload.items()
                              if key != "intent"}, separators=(",", ":")),
                  include_animation=False)
        if game.winner is not None:
            ending = "eight_ball"
            break

    score = (float(game.winner == qwen_seat) if game.winner is not None else 0.5)
    first = game.history[0] if game.history else None
    last = game.last or {}
    terminal = None
    if ending == "eight_ball":
        terminal = {
            "player": last["player"], "phase_before": last["phase_before"],
            "foul": last["foul"], "scratch": last["scratch"],
            "early_eight": (last["phase_before"] != "break" and
                            "8" not in last["legal_targets_before"]),
            "called_eight": last["action"].get("call_ball") == "8",
            "pocketed": last["pocketed"],
        }
    summary = {
        "kind": kind, "seed": seed, "qwen_seat": qwen_seat,
        "opening": opening["opening"],
        "opening_sha256": opening["state_sha256"],
        "geometry_sha256": opening["geometry_sha256"],
        "search_simulations": SEARCH_SIMULATIONS,
        "winner": game.winner, "ending": ending, "invalid": invalid,
        "shots": len(game.history), "groups": game.groups,
        "first_shot_phase": first["phase_before"] if first else None,
        "first_shooter": first["player"] if first else None,
        "break_pocketed": first["pocketed"] if kind == "break" and first else [],
        "break_foul": first["foul"] if kind == "break" and first else None,
        "break_winner_after": first["winner_after"] if kind == "break" and first else None,
        "terminal_shot": terminal,
        "qwen_fouls": sum(row["foul"] for row in game.history
                          if row["player"] == qwen_seat),
        "search_fouls": sum(row["foul"] for row in game.history
                            if row["player"] != qwen_seat),
        "qwen_called_pots": sum(row["called_pot"] for row in game.history
                                if row["player"] == qwen_seat),
        "search_called_pots": sum(row["called_pot"] for row in game.history
                                  if row["player"] != qwen_seat),
        "qwen_calls": model_calls,
        "qwen_prompt_tokens_reported": prompt_tokens,
        "qwen_completion_tokens_reported": completion_tokens,
    }
    return score, summary


def run(kind: str, seed: int, qwen_seat: int) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    closed = False
    try:
        def reply(game: Game, shot_number: int):
            return _qwen_reply(client, tid, game, shot_number)

        score, summary = play_game(kind, seed, qwen_seat, reply)
        client.trajectories.log_reward(
            tid, name=REWARD_NAME, value=score, min_value=0, max_value=1,
            weight=1, explanation=json.dumps(summary, separators=(",", ":")),
        )
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        closed = True
    except TruncatedQwen:
        client.trajectories.complete(tid, termination_reason="TRUNCATION")
        closed = True
    finally:
        if not closed:
            client.trajectories.complete(tid, termination_reason="ERROR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--qwen-seat", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.kind, args.seed, args.qwen_seat)
