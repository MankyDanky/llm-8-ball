"""Guarded v8 full-game A/B; only learner observation/angle parser varies."""

from __future__ import annotations

import argparse
import json
import os

from trajectory import Client

from league_v4.harness import (
    MAX_SHOTS, POLICY_TURN_TOKEN_CAP, _normalize_reply, _result,
    actor_shot_quality, episode_identity, new_game,
    observation as control_observation,
)
from league_v4.opponents import FrozenDeploymentOpponent, Reply
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot as parse_control_shot
from state_action_v9.prompt import observation as relative_observation
from state_action_v9.schema import _shot_object, parse_shot as parse_relative_shot


def play_episode(episode_id: int, actor, opponent, *, variant: str,
                 max_shots: int = MAX_SHOTS, game=None):
    if variant not in {"control", "relative"} or max_shots < 1:
        raise ValueError("Unknown variant or nonpositive shot limit")
    _, actor_seat = episode_identity(episode_id, "test")
    game = game if game is not None else new_game(episode_id, "test")
    qualities = []
    relative_actor_shots = 0
    for shot_number in range(max_shots):
        if game.winner is not None:
            return (_result(game, episode_id, "test", actor_seat,
                            "eight_ball", "ENV_DONE", qualities), relative_actor_shots)
        shooter = game.turn
        is_actor = shooter == actor_seat
        task = game.task()
        prompt = (relative_observation(game, shot_number)
                  if is_actor and variant == "relative" else
                  control_observation(game, shot_number))
        reply = _normalize_reply((actor if is_actor else opponent)(task, prompt))
        if reply.finish_reason in {"length", "max_tokens"}:
            ending = "actor_truncated" if is_actor else "opponent_truncated"
            reason = "TRUNCATION" if is_actor else "ERROR"
            return (_result(game, episode_id, "test", actor_seat,
                            ending, reason, qualities), relative_actor_shots)
        try:
            parser = (parse_relative_shot if is_actor and variant == "relative"
                      else parse_control_shot)
            parsed = parser(reply.raw, task)
        except (ValueError, KeyError, TypeError) as exc:
            game.winner = 1 - shooter
            if is_actor:
                qualities.append(0.0)
            ending = "invalid_actor_shot" if is_actor else "invalid_opponent_shot"
            return (_result(game, episode_id, "test", actor_seat,
                            ending, "ENV_DONE", qualities, str(exc)),
                    relative_actor_shots)
        if is_actor and variant == "relative" and "aim_offset_deg" in _shot_object(reply.raw):
            relative_actor_shots += 1
        action_json = json.dumps({key: value for key, value in parsed.payload.items()
                                  if key != "intent"}, separators=(",", ":"))
        game.play(action_json, include_animation=False)
        if is_actor:
            qualities.append(actor_shot_quality(task, parsed, game.last))
        if game.winner is not None:
            return (_result(game, episode_id, "test", actor_seat,
                            "eight_ball", "ENV_DONE", qualities), relative_actor_shots)
    return (_result(game, episode_id, "test", actor_seat,
                    "shot_limit", "ENV_DONE", qualities), relative_actor_shots)


def run(episode_id: int, variant: str, deployment_id: str) -> None:
    client = Client()
    tid = client.trajectories.create().tid
    completed = False
    fixed = None
    fixed_ok = False
    try:
        api_key = os.environ.get("POOL_MATCH_ORG_KEY")
        if not api_key:
            raise ValueError("Frozen opponent requires organization key secret")
        fixed = FrozenDeploymentOpponent(deployment_id, api_key)

        def actor(task: dict, prompt: str) -> Reply:
            del task
            completion = client.chat.completions.create(
                model="policy",
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}],
                x_trajectory_id=tid, max_tokens=POLICY_TURN_TOKEN_CAP,
            )
            choice = completion.choices[0]
            return Reply(choice.message.content or "", choice.finish_reason)

        result, relative_count = play_episode(episode_id, actor, fixed,
                                              variant=variant)
        if result.termination_reason == "ENV_DONE":
            summary = result.summary() | {"relative_actor_shots": relative_count}
            client.trajectories.log_reward(
                tid, name="league_v4_reward", value=result.reward,
                explanation=json.dumps(summary, separators=(",", ":")),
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
        if fixed is not None:
            fixed.close(success=fixed_ok)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--variant", choices=("control", "relative"), required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    run(args.episode_id, args.variant, args.deployment_id)


if __name__ == "__main__":
    main()
