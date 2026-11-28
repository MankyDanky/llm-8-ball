"""Paired full-game evaluation of v7 and v4 learner observations.

The game state, transitions, strict physical action parser, reward, openings,
and opponent policy come from league_v4 unchanged. The fixed opponent always
sees the v4 observation. The learner sees the selected v4 or v7 observation.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable

from physics_v2.engine import legal_targets
from physics_v3.prompt import SYSTEM_PROMPT as V4_SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from physics_v7.prompt import SYSTEM_PROMPT as V7_SYSTEM_PROMPT
from physics_v7.prompt import render_prompt
from play.server import Game

from league_v4.harness import (
    MAX_SHOTS, POLICY_TURN_TOKEN_CAP, EpisodeResult, _normalize_reply, _result,
    actor_shot_quality, episode_identity, new_game,
    observation as opponent_observation,
)
from league_v4.opponents import FrozenDeploymentOpponent, PhysicsSearchOpponent, Reply


Policy = Callable[[dict, str], Reply | str]
LEARNER_PROMPTS = ("v4", "v7")


def observation(game: Game, shot_number: int) -> str:
    """Keep the v4 league context header and use the v7 shot view."""
    task = game.task()
    header = (f"Match shot {shot_number + 1}; you are player {game.turn + 1}. "
              f"Your group: {game.groups[game.turn]}; opponent group: "
              f"{game.groups[1 - game.turn]}. ")
    if game.groups[game.turn] == "open":
        present = {ball["id"] for ball in game.balls}
        solids = len(present & {str(i) for i in range(1, 8)})
        stripes = len(present & {str(i) for i in range(9, 16)})
        header += ("The table is open; a legal called pot assigns groups. "
                   f"Solids remaining: {solids}; stripes remaining: {stripes}.")
    else:
        group_counts = [len(legal_targets(game.task(seat)) - {"8"})
                        for seat in (0, 1)]
        header += (f"Your remaining group balls: {group_counts[game.turn]}; "
                   f"opponent remaining group balls: {group_counts[1 - game.turn]}.")
    return header + "\n" + render_prompt(task)


def learner_observation(game: Game, shot_number: int,
                        learner_prompt: str) -> str:
    if learner_prompt == "v4":
        return opponent_observation(game, shot_number)
    if learner_prompt == "v7":
        return observation(game, shot_number)
    raise ValueError(f"Unknown learner prompt {learner_prompt!r}")


def play_episode(episode_id: int, split: str, actor: Policy, opponent: Policy,
                 *, learner_prompt: str = "v7", max_shots: int = MAX_SHOTS,
                 game: Game | None = None) -> EpisodeResult:
    """Play one v4-rules game with separate learner and opponent observations."""
    if max_shots < 1:
        raise ValueError("max_shots must be positive")
    if learner_prompt not in LEARNER_PROMPTS:
        raise ValueError(f"Unknown learner prompt {learner_prompt!r}")
    _, actor_seat = episode_identity(episode_id, split)
    game = game if game is not None else new_game(episode_id, split)
    qualities: list[float] = []
    for shot_number in range(max_shots):
        if game.winner is not None:
            return _result(game, episode_id, split, actor_seat,
                           "eight_ball", "ENV_DONE", qualities)
        shooter = game.turn
        is_actor = shooter == actor_seat
        task = game.task()
        text = (learner_observation(game, shot_number, learner_prompt) if is_actor else
                opponent_observation(game, shot_number))
        reply = _normalize_reply((actor if is_actor else opponent)(task, text))
        if reply.finish_reason in {"length", "max_tokens"}:
            if is_actor:
                return _result(game, episode_id, split, actor_seat,
                               "actor_truncated", "TRUNCATION", qualities)
            return _result(game, episode_id, split, actor_seat,
                           "opponent_truncated", "ERROR", qualities)
        try:
            parsed = parse_shot(reply.raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            game.winner = 1 - shooter
            if is_actor:
                qualities.append(0.0)
            return _result(game, episode_id, split, actor_seat,
                           "invalid_actor_shot" if is_actor else "invalid_opponent_shot",
                           "ENV_DONE", qualities, str(exc))
        action_json = json.dumps({key: value for key, value in parsed.payload.items()
                                  if key != "intent"}, separators=(",", ":"))
        game.play(action_json, include_animation=False)
        if is_actor:
            qualities.append(actor_shot_quality(task, parsed, game.last))
        if game.winner is not None:
            return _result(game, episode_id, split, actor_seat,
                           "eight_ball", "ENV_DONE", qualities)
    return _result(game, episode_id, split, actor_seat,
                   "shot_limit", "ENV_DONE", qualities)


def run(episode_id: int, split: str, opponent_kind: str,
        *, deployment_id: str | None = None, search_simulations: int = 24,
        learner_prompt: str = "v7") -> None:
    """Managed entrypoint with only learner turns on the trainable trajectory."""
    from trajectory import Client

    if learner_prompt not in LEARNER_PROMPTS:
        raise ValueError(f"Unknown learner prompt {learner_prompt!r}")

    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed: FrozenDeploymentOpponent | PhysicsSearchOpponent | None = None
    fixed_ok = False
    try:
        if opponent_kind == "physics":
            fixed = PhysicsSearchOpponent(search_simulations)
        elif opponent_kind == "frozen":
            opponent_key = os.environ.get("POOL_MATCH_ORG_KEY")
            if not deployment_id or not opponent_key:
                raise ValueError("Frozen opponent requires deployment ID and secret API key")
            fixed = FrozenDeploymentOpponent(deployment_id, opponent_key)
        else:
            raise ValueError("Opponent must be physics or frozen")

        def actor(task: dict, text: str) -> Reply:
            del task
            completion = client.chat.completions.create(
                model="policy",
                messages=[
                    {"role": "system", "content": (
                        V4_SYSTEM_PROMPT if learner_prompt == "v4" else V7_SYSTEM_PROMPT)},
                    {"role": "user", "content": text},
                ],
                x_trajectory_id=tid,
                max_tokens=POLICY_TURN_TOKEN_CAP,
            )
            choice = completion.choices[0]
            return Reply(choice.message.content or "", choice.finish_reason)

        result = play_episode(episode_id, split, actor, fixed,
                              learner_prompt=learner_prompt)
        if result.termination_reason == "ENV_DONE":
            client.trajectories.log_reward(
                tid, name="league_v4_reward", value=result.reward,
                explanation=json.dumps(result.summary(), separators=(",", ":")),
            )
            client.trajectories.log_reward(
                tid, name="league_v4_match_outcome", value=result.outcome,
                weight=0,
            )
        client.trajectories.complete(tid, termination_reason=result.termination_reason)
        completed = True
        fixed_ok = result.termination_reason != "ERROR"
    except Exception:
        if not completed:
            client.trajectories.complete(tid, termination_reason="ERROR")
        raise
    finally:
        if isinstance(fixed, FrozenDeploymentOpponent):
            fixed.close(success=fixed_ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--opponent", choices=("physics", "frozen"), default="physics")
    parser.add_argument("--deployment-id")
    parser.add_argument("--search-simulations", type=int, default=24)
    parser.add_argument("--learner-prompt", choices=LEARNER_PROMPTS, default="v7")
    args = parser.parse_args()
    run(args.episode_id, args.split, args.opponent,
        deployment_id=args.deployment_id,
        search_simulations=args.search_simulations,
        learner_prompt=args.learner_prompt)
