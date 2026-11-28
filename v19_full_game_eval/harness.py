"""Run the exact playable v3 parser and guarded physics against frozen opponents."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from types import FunctionType
from typing import Callable

from league_v4.harness import observation as v4_observation, play_episode
from league_v4.opponents import PhysicsSearchOpponent, Reply
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v8.guard import score as guarded_score
from play.server import Game
from prompt_v14 import observation as v14_observation

from v19_full_game_eval.openings import load_opening


PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
TRAIN_RUN_ID = "trn_bf507f67e88d44cfa756f441167c1ae3"
STEP49_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
STEP49_DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
PARENT_CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
PARENT_DEPLOYMENT_ENV = "POOL_PILOT_DEPLOYMENT_ID"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
VERSION = "v19-full-game-eval-v1"
REWARD_NAME = "v19_full_game_outcome"
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 4096
MAX_SHOTS = 80
OPPONENTS = ("step49", "search8", "parent")
Policy = Callable[[dict, str], Reply | str]


def _guarded_search_method():
    """Bind the existing search8 algorithm to the game's guarded scorer.

    The uploaded v8 engine shim already points its `score` there. Bind it
    explicitly so local replay makes exactly the same search decisions.
    """
    original = PhysicsSearchOpponent.__call__
    namespace = dict(original.__globals__)
    namespace["score"] = guarded_score
    return FunctionType(original.__code__, namespace, original.__name__,
                        original.__defaults__, original.__closure__)


class GuardedSearch8(PhysicsSearchOpponent):
    __call__ = _guarded_search_method()


def messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _reply(value: Reply | str) -> Reply:
    result = value if isinstance(value, Reply) else Reply(value)
    if not isinstance(result.raw, str) or result.finish_reason not in {
            None, "stop", "length", "max_tokens"}:
        raise RuntimeError("Malformed or unusable model reply")
    return result


def guarded() -> None:
    scope = Game.play.__globals__
    if (getattr(scope.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(scope.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Full-game evaluation requires guarded playable physics")


def make_game(stage: str, kind: str, seed: int) -> Game:
    opening = load_opening(stage, kind, seed)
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


def play_game(stage: str, kind: str, seed: int, actor_seat: int,
              opponent_kind: str, actor: Policy, opponent: Policy,
              *, max_shots: int = MAX_SHOTS) -> tuple[object, dict]:
    if type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Actor seat must be 0 or 1")
    if opponent_kind not in OPPONENTS:
        raise ValueError("Unknown fixed opponent")
    guarded()
    opening = load_opening(stage, kind, seed)
    game = make_game(stage, kind, seed)
    actor_prompts: list[str] = []
    opponent_prompts: list[str] = []
    actor_replies: list[str] = []
    opponent_replies: list[str] = []

    def actor_v14(task: dict, supplied_v4: str) -> Reply:
        if task != game.task() or supplied_v4 != v4_observation(game, len(game.history)):
            raise RuntimeError("Game state changed before actor inference")
        text = v14_observation(game, len(game.history))
        actor_prompts.append(digest(text))
        reply = _reply(actor(task, text))
        actor_replies.append(digest(reply.raw))
        return reply

    def fixed(task: dict, supplied_v4: str) -> Reply:
        if task != game.task() or supplied_v4 != v4_observation(game, len(game.history)):
            raise RuntimeError("Game state changed before opponent inference")
        prompt = (v14_observation(game, len(game.history))
                  if opponent_kind == "parent" else supplied_v4)
        opponent_prompts.append(digest(prompt))
        reply = _reply(opponent(task, prompt))
        opponent_replies.append(digest(reply.raw))
        return reply

    result = play_episode(actor_seat, "test", actor_v14, fixed,
                          max_shots=max_shots, game=game)
    summary = result.summary() | {
        "version": VERSION, "stage": stage, "kind": kind, "seed": seed,
        "rack_seed": seed, "actor_seat": actor_seat,
        "opponent_kind": opponent_kind,
        "opening_sha256": opening["state_sha256"],
        "opening_geometry_sha256": opening["geometry_sha256"],
        "actor_prompt_sha256": actor_prompts,
        "opponent_prompt_sha256": opponent_prompts,
        "actor_reply_sha256": actor_replies,
        "opponent_reply_sha256": opponent_replies,
        "actor_prompt_mode": "prompt-v14",
        "opponent_prompt_mode": (
            "league-v4" if opponent_kind == "step49" else
            "prompt-v14" if opponent_kind == "parent" else "local-search8"),
        "output_token_cap": MAX_TOKENS,
        "history": game.history,
    }
    return result, summary


class FrozenCheckpoint:
    def __init__(self, api_key: str, deployment_id: str, checkpoint_id: str):
        from trajectory import Client
        self.client = Client(api_key=api_key)
        deployment = self.client.deployments.retrieve(deployment_id)
        if (deployment.status != "DEPLOYED" or
                deployment.deployment_id != deployment_id or
                deployment.agent_id != PROJECT_ID or
                deployment.checkpoint_id != checkpoint_id or
                deployment.base_model_slug != MODEL or
                deployment.role != "test" or not deployment.test_model_slug):
            raise RuntimeError("Fixed deployment differs from its pinned checkpoint")
        self.deployment_id = deployment_id
        self.model_slug = deployment.test_model_slug
        self.tid = self.client.trajectories.create().tid
        self.closed = False

    def __call__(self, _task: dict, prompt: str) -> Reply:
        completion = self.client.deployments.create_chat_completion(
            self.deployment_id, model=self.model_slug, messages=messages(prompt),
            x_trajectory_id=self.tid, disable_thinking=True,
            temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
        choice = completion.choices[0]
        return _reply(Reply(choice.message.content or "", choice.finish_reason))

    def close(self, *, success: bool) -> None:
        if not self.closed:
            self.client.trajectories.complete(
                self.tid, termination_reason="ENV_DONE" if success else "ERROR")
            self.closed = True


def run(stage: str, kind: str, seed: int, actor_seat: int,
        opponent_kind: str) -> None:
    """Managed entrypoint; importing this module never makes a cloud call."""
    if opponent_kind not in OPPONENTS:
        raise ValueError("Unknown fixed opponent")
    from trajectory import Client
    client = Client()
    tid = client.trajectories.create().tid
    fixed: FrozenCheckpoint | GuardedSearch8 | None = None
    completed = False
    result = None
    try:
        if opponent_kind == "step49":
            org_key = os.environ.get(SECRET_NAME)
            if not org_key:
                raise ValueError(f"Missing fixed-opponent secret {SECRET_NAME}")
            fixed = FrozenCheckpoint(org_key, STEP49_DEPLOYMENT_ID,
                                     STEP49_CHECKPOINT_ID)
        elif opponent_kind == "parent":
            org_key = os.environ.get(SECRET_NAME)
            deployment_id = os.environ.get(PARENT_DEPLOYMENT_ENV)
            if not org_key or not deployment_id:
                raise ValueError("Parent comparison requires org key and pinned deployment")
            fixed = FrozenCheckpoint(org_key, deployment_id,
                                     PARENT_CHECKPOINT_ID)
        else:
            fixed = GuardedSearch8(8)

        def actor(_task: dict, prompt: str) -> Reply:
            response = client.chat.completions.create(
                model="policy", messages=messages(prompt),
                x_trajectory_id=tid, disable_thinking=True,
                temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS)
            choice = response.choices[0]
            return _reply(Reply(choice.message.content or "", choice.finish_reason))

        result, summary = play_game(stage, kind, seed, actor_seat,
                                    opponent_kind, actor, fixed)
        if isinstance(fixed, FrozenCheckpoint):
            summary["opponent_trajectory_id"] = fixed.tid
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
        if isinstance(fixed, FrozenCheckpoint):
            fixed.close(success=completed and result is not None and
                        result.termination_reason == "ENV_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "confirm"), required=True)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--opponent", choices=OPPONENTS, required=True)
    args = parser.parse_args()
    run(args.stage, args.kind, args.seed, args.actor_seat, args.opponent)
