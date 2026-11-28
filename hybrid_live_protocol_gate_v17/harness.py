"""One full game: pilot step 10 versus the actual playable step-49 policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Callable

from league_v4.harness import observation as v4_observation
from league_v4.harness import play_episode
from league_v4.opponents import Reply
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game
from prompt_v14 import observation as v14_observation

from hybrid_live_protocol_gate_v17.openings import load_opening


PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
CANDIDATE_CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
STEP49_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
STEP49_DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
VERSION = "hybrid-live-protocol-gate-v17"
REWARD_NAME = "hybrid_v17_live_protocol_match_outcome"
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 4096
MAX_SHOTS = 80
Policy = Callable[[dict, str], Reply | str]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def messages(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}]


def _reply(value: Reply | str) -> Reply:
    reply = value if isinstance(value, Reply) else Reply(value)
    if not isinstance(reply.raw, str):
        raise TypeError("A policy must return JSON text")
    if reply.finish_reason not in {None, "stop", "length", "max_tokens"}:
        raise RuntimeError(f"Unusable model finish reason: {reply.finish_reason}")
    return reply


def guarded() -> None:
    scope = Game.play.__globals__
    if (getattr(scope.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(scope.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Promotion gate requires the guarded playable physics")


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
              actor: Policy, fixed: Policy, *, max_shots: int = MAX_SHOTS) -> tuple[object, dict]:
    """Run one game with the candidate's v14 and live step-49's v4 observation."""
    if type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Actor seat must be 0 or 1")
    guarded()
    opening = load_opening(stage, kind, seed)
    game = make_game(stage, kind, seed)
    actor_prompts: list[str] = []
    fixed_prompts: list[str] = []
    actor_replies: list[str] = []
    fixed_replies: list[str] = []

    def candidate_prompt(task: dict, supplied_v4: str) -> str:
        shot_number = len(game.history)
        if task != game.task() or supplied_v4 != v4_observation(game, shot_number):
            raise RuntimeError("Game state changed during candidate prompt selection")
        return v14_observation(game, shot_number)

    def actor_v14(task: dict, supplied_v4: str) -> Reply:
        text = candidate_prompt(task, supplied_v4)
        actor_prompts.append(digest(text))
        reply = _reply(actor(task, text))
        actor_replies.append(digest(reply.raw))
        return reply

    def fixed_live(task: dict, supplied_v4: str) -> Reply:
        if task != game.task() or supplied_v4 != v4_observation(game, len(game.history)):
            raise RuntimeError("Game state changed during live step-49 prompt selection")
        text = supplied_v4
        fixed_prompts.append(digest(text))
        reply = _reply(fixed(task, text))
        fixed_replies.append(digest(reply.raw))
        return reply

    # play_episode owns the unchanged v3 parser, Game.play rules, invalid-shot
    # forfeits, and terminal handling. Episode IDs 0/1 select the actor seat.
    result = play_episode(actor_seat, "test", actor_v14, fixed_live,
                          max_shots=max_shots, game=game)
    summary = result.summary() | {
        "version": VERSION, "stage": stage, "kind": kind, "seed": seed,
        "rack_seed": seed, "actor_seat": actor_seat,
        "opening_sha256": opening["state_sha256"],
        "opening_geometry_sha256": opening["geometry_sha256"],
        "actor_prompt_sha256": actor_prompts,
        "fixed_prompt_sha256": fixed_prompts,
        "actor_reply_sha256": actor_replies,
        "fixed_reply_sha256": fixed_replies,
        "candidate_prompt_mode": "prompt-v14",
        "fixed_prompt_mode": "league-v4",
        "output_token_cap": MAX_TOKENS,
        "history": game.history,
    }
    return result, summary


class FixedStep49:
    """Pinned live step-49 deployment with its league-v4 observation."""

    def __init__(self, api_key: str):
        from trajectory import Client

        self.client = Client(api_key=api_key)
        deployment = self.client.deployments.retrieve(STEP49_DEPLOYMENT_ID)
        if (deployment.status != "DEPLOYED" or
                deployment.deployment_id != STEP49_DEPLOYMENT_ID or
                deployment.agent_id != PROJECT_ID or
                deployment.checkpoint_id != STEP49_CHECKPOINT_ID or
                deployment.base_model_slug != MODEL or
                deployment.role != "test" or
                not deployment.test_model_slug):
            raise RuntimeError("Frozen opponent is not the exact playable step-49 checkpoint")
        self.model_slug = deployment.test_model_slug
        self.tid = self.client.trajectories.create().tid
        self.closed = False

    def __call__(self, _task: dict, text: str) -> Reply:
        completion = self.client.deployments.create_chat_completion(
            STEP49_DEPLOYMENT_ID,
            model=self.model_slug, messages=messages(text),
            x_trajectory_id=self.tid, disable_thinking=True,
            temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS,
        )
        choice = completion.choices[0]
        return _reply(Reply(choice.message.content or "", choice.finish_reason))

    def close(self, *, success: bool) -> None:
        if not self.closed:
            self.client.trajectories.complete(
                self.tid, termination_reason="ENV_DONE" if success else "ERROR")
            self.closed = True


def run(stage: str, kind: str, seed: int, actor_seat: int) -> None:
    """Managed entrypoint; a local import or spec build submits nothing."""
    org_key = os.environ.get(SECRET_NAME)
    if not org_key:
        raise ValueError(f"Missing fixed-opponent secret {SECRET_NAME}")
    from trajectory import Client

    client = Client()
    tid = client.trajectories.create().tid
    fixed: FixedStep49 | None = None
    completed = False
    result = None
    try:
        fixed = FixedStep49(org_key)

        def actor(_task: dict, text: str) -> Reply:
            response = client.chat.completions.create(
                model="policy", messages=messages(text), x_trajectory_id=tid,
                disable_thinking=True,
                temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS,
            )
            choice = response.choices[0]
            return _reply(Reply(choice.message.content or "", choice.finish_reason))

        result, summary = play_game(stage, kind, seed, actor_seat, actor, fixed)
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
    parser.add_argument("--stage", choices=("dev", "confirm"), required=True)
    parser.add_argument("--kind", choices=("post", "break"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.stage, args.kind, args.seed, args.actor_seat)
