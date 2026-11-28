"""Same-checkpoint full-game A/B: change only actor open-table hint coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Callable

from league_v4.harness import observation as v4_observation
from league_v4.harness import play_episode
from league_v4.opponents import FrozenDeploymentOpponent, Reply
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game
from prompt_gate_v12.openings import load_opening
from prompt_v12.coverage import observation as v12_observation


VERSION = "prompt-gate-v12"
REWARD_NAME = "prompt_v12_full_game_outcome"
DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
VARIANTS = ("v4", "v12")
Policy = Callable[[dict, str], Reply | str]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def guarded() -> None:
    scope = Game.play.__globals__
    if (getattr(scope.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(scope.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Prompt gate requires the guarded playable physics")


def make_game(kind: str, seed: int) -> Game:
    opening = load_opening(kind, seed)
    game = Game(shot_spec="v3")
    game.balls = [ball.copy() for ball in opening["balls"]]
    game.phase = "regular" if kind == "post" else "break"
    game.placement = "none" if kind == "post" else "behind_line"
    game.groups = ["open", "open"]
    game.turn = 0
    game.winner = None
    game.last = None
    game.history = []
    game.rack_seed = seed
    game.opening_sha256 = opening["state_sha256"]
    return game


def play_game(kind: str, seed: int, actor_seat: int, variant: str,
              actor: Policy, fixed: Policy, *, max_shots: int = 80) -> tuple[object, dict]:
    if type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Actor seat must be 0 or 1")
    if variant not in VARIANTS:
        raise ValueError("Unknown prompt variant")
    guarded()
    opening = load_opening(kind, seed)
    game = make_game(kind, seed)
    actor_prompt_hashes: list[str] = []
    fixed_prompt_hashes: list[str] = []
    actor_reply_hashes: list[str] = []
    fixed_reply_hashes: list[str] = []

    def actor_with_prompt(task: dict, current_v4: str) -> Reply | str:
        shot_number = len(game.history)
        if current_v4 != v4_observation(game, shot_number) or task != game.task():
            raise RuntimeError("Actor state changed during prompt selection")
        chosen = (current_v4 if variant == "v4" else
                  v12_observation(game, shot_number))
        actor_prompt_hashes.append(digest(chosen))
        reply = actor(task, chosen)
        actor_reply_hashes.append(digest(reply.raw if isinstance(reply, Reply) else reply))
        return reply

    def fixed_with_v4(task: dict, current_v4: str) -> Reply | str:
        if current_v4 != v4_observation(game, len(game.history)) or task != game.task():
            raise RuntimeError("Fixed opponent state changed during prompt selection")
        fixed_prompt_hashes.append(digest(current_v4))
        reply = fixed(task, current_v4)
        fixed_reply_hashes.append(digest(reply.raw if isinstance(reply, Reply) else reply))
        return reply

    # play_episode owns the unchanged strict v3 parser, transition, terminal
    # handling, and 80-shot cap. Its ID parity selects the actor seat.
    result = play_episode(actor_seat, "test", actor_with_prompt, fixed_with_v4,
                          max_shots=max_shots, game=game)
    summary = result.summary() | {
        "version": VERSION, "variant": variant, "kind": kind, "seed": seed,
        "rack_seed": seed, "actor_seat": actor_seat,
        "opening_sha256": opening["state_sha256"],
        "opening_geometry_sha256": opening["geometry_sha256"],
        "actor_prompt_sha256": actor_prompt_hashes,
        "fixed_prompt_sha256": fixed_prompt_hashes,
        "actor_reply_sha256": actor_reply_hashes,
        "fixed_reply_sha256": fixed_reply_hashes,
        "history": game.history,
    }
    return result, summary


def run(kind: str, seed: int, actor_seat: int, variant: str) -> None:
    """One managed native trajectory, with the opponent on its own client."""
    if not os.environ.get(SECRET_NAME):
        raise ValueError(f"Missing fixed-opponent secret {SECRET_NAME}")
    from trajectory import Client

    client = Client()
    tid = client.trajectories.create().tid
    fixed: FrozenDeploymentOpponent | None = None
    result = None
    completed = False
    try:
        fixed = FrozenDeploymentOpponent(DEPLOYMENT_ID, os.environ[SECRET_NAME])

        def actor(_task: dict, text: str) -> Reply:
            completion = client.chat.completions.create(
                model="policy", x_trajectory_id=tid,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": text}],
                max_tokens=1024,
            )
            choice = completion.choices[0]
            return Reply(choice.message.content or "", choice.finish_reason)

        result, summary = play_game(kind, seed, actor_seat, variant, actor, fixed)
        summary["fixed_trajectory_id"] = fixed.tid
        if result.termination_reason == "ENV_DONE":
            client.trajectories.log_reward(
                tid, name=REWARD_NAME, value=result.outcome,
                explanation=json.dumps(summary, separators=(",", ":")))
        client.trajectories.complete(tid, termination_reason=result.termination_reason)
        completed = True
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise
    finally:
        if fixed is not None:
            fixed.close(success=(completed and result is not None and
                                 result.termination_reason == "ENV_DONE"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    run(args.kind, args.seed, args.actor_seat, args.variant)
