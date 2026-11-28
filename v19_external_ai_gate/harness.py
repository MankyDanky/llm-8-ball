"""One guarded varied-break game: managed external AI versus frozen v19 Qwen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Callable

from league_v4.harness import observation as v4_observation, play_episode
from league_v4.opponents import Reply
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game
from prompt_v14 import observation as v14_observation

from v19_external_ai_gate.openings import load_opening


PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
DEPLOYMENT_ENV = "POOL_BOT_DEPLOYMENT_ID"
CHECKPOINT_ENV = "POOL_BOT_CHECKPOINT_ID"
VERSION = "v19-external-varied-break-v1"
REWARD_NAME = "v19_external_full_game_outcome"
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 4096
MAX_SHOTS = 80
Policy = Callable[[dict, str], Reply | str]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}]


def _reply(value: Reply | str) -> Reply:
    reply = value if isinstance(value, Reply) else Reply(value)
    if not isinstance(reply.raw, str) or reply.finish_reason not in {
            None, "stop", "length", "max_tokens"}:
        raise RuntimeError("Malformed or unusable model reply")
    return reply


def guarded() -> None:
    scope = Game.play.__globals__
    if (getattr(scope.get("simulate"), "__module__", None) != "physics_v8.guard" or
            getattr(scope.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("External match requires guarded playable physics")


def make_game(stage: str, seed: int) -> Game:
    opening = load_opening(stage, seed)
    game = Game(shot_spec="v3")
    game.balls = [ball.copy() for ball in opening["balls"]]
    game.phase = "break"
    game.placement = "behind_line"
    game.groups = ["open", "open"]
    game.turn = 0
    game.winner = None
    game.last = None
    game.history = []
    game.rack_seed = seed
    game.opening_sha256 = opening["state_sha256"]
    return game


def play_game(stage: str, seed: int, actor_seat: int,
              actor: Policy, fixed: Policy, *, max_shots: int = MAX_SHOTS):
    """Both AIs receive the same v14 observation and unrestricted v3 controls."""
    if stage not in ("dev", "confirm") or type(actor_seat) is not int or actor_seat not in (0, 1):
        raise ValueError("Invalid stage or actor seat")
    guarded()
    opening = load_opening(stage, seed)
    game = make_game(stage, seed)
    actor_prompts, fixed_prompts, actor_replies, fixed_replies = [], [], [], []

    def prompt(task: dict, supplied_v4: str) -> str:
        shot_number = len(game.history)
        if task != game.task() or supplied_v4 != v4_observation(game, shot_number):
            raise RuntimeError("Game state changed during v14 prompt selection")
        return v14_observation(game, shot_number)

    def actor_v14(task: dict, supplied_v4: str) -> Reply:
        text = prompt(task, supplied_v4)
        actor_prompts.append(digest(text))
        reply = _reply(actor(task, text))
        actor_replies.append(digest(reply.raw))
        return reply

    def fixed_v14(task: dict, supplied_v4: str) -> Reply:
        text = prompt(task, supplied_v4)
        fixed_prompts.append(digest(text))
        reply = _reply(fixed(task, text))
        fixed_replies.append(digest(reply.raw))
        return reply

    result = play_episode(actor_seat, "test", actor_v14, fixed_v14,
                          max_shots=max_shots, game=game)
    summary = result.summary() | {
        "version": VERSION, "stage": stage, "kind": "break", "seed": seed,
        "rack_seed": seed, "actor_seat": actor_seat,
        "opening_sha256": opening["state_sha256"],
        "opening_geometry_sha256": opening["geometry_sha256"],
        "rack_parameters": opening["rack_parameters"],
        "actor_prompt_sha256": actor_prompts,
        "fixed_prompt_sha256": fixed_prompts,
        "actor_reply_sha256": actor_replies,
        "fixed_reply_sha256": fixed_replies,
        "prompt_mode": "prompt-v14",
        "output_token_cap": MAX_TOKENS,
        "history": game.history,
    }
    return result, summary


class FixedCandidate:
    def __init__(self, api_key: str, deployment_id: str, checkpoint_id: str):
        from trajectory import Client

        self.client = Client(api_key=api_key)
        self.deployment_id = deployment_id
        deployment = self.client.deployments.retrieve(deployment_id)
        if (deployment.status != "DEPLOYED" or
                deployment.deployment_id != deployment_id or
                deployment.agent_id != PROJECT_ID or
                deployment.checkpoint_id != checkpoint_id or
                deployment.base_model_slug != MODEL or
                deployment.role != "test" or not deployment.test_model_slug):
            raise RuntimeError("Fixed Qwen is not the selected v19 checkpoint")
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


def run(stage: str, seed: int, actor_seat: int) -> None:
    org_key = os.environ.get(SECRET_NAME)
    deployment_id = os.environ.get(DEPLOYMENT_ENV)
    checkpoint_id = os.environ.get(CHECKPOINT_ENV)
    if not org_key or not deployment_id or not checkpoint_id:
        raise ValueError("Missing fixed-bot secret or checkpoint binding")
    from trajectory import Client

    client = Client()
    tid = client.trajectories.create().tid
    fixed: FixedCandidate | None = None
    completed = False
    result = None
    try:
        fixed = FixedCandidate(org_key, deployment_id, checkpoint_id)

        def actor(_task: dict, prompt: str) -> Reply:
            response = client.chat.completions.create(
                model="policy", messages=messages(prompt), x_trajectory_id=tid,
                disable_thinking=True, temperature=TEMPERATURE, top_p=TOP_P,
                max_tokens=MAX_TOKENS)
            choice = response.choices[0]
            return _reply(Reply(choice.message.content or "", choice.finish_reason))

        result, summary = play_game(stage, seed, actor_seat, actor, fixed)
        summary["fixed_trajectory_id"] = fixed.tid
        summary["fixed_deployment_id"] = deployment_id
        summary["fixed_checkpoint_id"] = checkpoint_id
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
            fixed.close(success=completed and result is not None and
                        result.termination_reason == "ENV_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "confirm"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.stage, args.seed, args.actor_seat)
