"""Managed full-match evaluation against the trained Qwen deployment."""

from __future__ import annotations

import argparse
import json
import os
import random

from trajectory import Client

from play.server import Game
from engine import Action, SYSTEM_PROMPT, render_prompt
from generate import make_break


DEPLOYMENT_ID = "dpy_b6af484f3bf8492e98937494448b8014"
MAX_SHOTS = 80


def run(seed: int, actor_seat: int) -> None:
    actor = Client()
    actor_tid = actor.trajectories.create().tid
    opponent = Client(api_key=os.environ["POOL_MATCH_ORG_KEY"])
    opponent_tid = None
    actor_complete = False
    opponent_complete = False
    try:
        deployment = opponent.deployments.retrieve(DEPLOYMENT_ID)
        if deployment.status != "DEPLOYED":
            raise RuntimeError("Trained Qwen deployment is not ready")
        opponent_tid = opponent.trajectories.create().tid

        game = Game()
        game.balls = make_break(seed, random.Random(8_202_600 + seed))["balls"]
        ending = "shot_limit"
        for _ in range(MAX_SHOTS):
            shooter = game.turn
            task = game.task()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_prompt(task)},
            ]
            if shooter == actor_seat:
                response = actor.chat.completions.create(
                    model="policy", messages=messages, x_trajectory_id=actor_tid,
                    max_tokens=1024,
                )
            else:
                response = opponent.deployments.create_chat_completion(
                    DEPLOYMENT_ID, model=deployment.test_model_slug,
                    messages=messages, x_trajectory_id=opponent_tid,
                    disable_thinking=True, max_tokens=320,
                )
            choice = response.choices[0]
            if choice.finish_reason in {"length", "max_tokens"}:
                if shooter == actor_seat:
                    actor.trajectories.complete(actor_tid, termination_reason="TRUNCATION")
                    actor_complete = True
                    opponent.trajectories.complete(opponent_tid, termination_reason="ENV_DONE")
                    opponent_complete = True
                    return
                game.winner = actor_seat
                ending = "qwen_truncated"
                break

            raw = choice.message.content or ""
            try:
                Action.parse(raw, task)
                game.play(raw, include_animation=False)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                game.winner = 1 - shooter
                ending = "invalid_actor_shot" if shooter == actor_seat else "invalid_qwen_shot"
                break
            if game.winner is not None:
                ending = "eight_ball"
                break

        result = (1.0 if game.winner == actor_seat else
                  0.0 if game.winner is not None else 0.5)
        summary = {
            "seed": seed,
            "actor_seat": actor_seat,
            "winner": game.winner,
            "ending": ending,
            "shots": len(game.history),
            "groups": game.groups,
            "actor_fouls": sum(item["foul"] for item in game.history
                               if item["player"] == actor_seat),
            "qwen_fouls": sum(item["foul"] for item in game.history
                              if item["player"] != actor_seat),
        }
        actor.trajectories.log_reward(
            actor_tid, name="match_result", value=result,
            explanation=json.dumps(summary, separators=(",", ":")),
        )
        actor.trajectories.complete(actor_tid, termination_reason="ENV_DONE")
        actor_complete = True
        opponent.trajectories.complete(opponent_tid, termination_reason="ENV_DONE")
        opponent_complete = True
    except Exception:
        if not actor_complete:
            actor.trajectories.complete(actor_tid, termination_reason="ERROR")
        if opponent_tid is not None and not opponent_complete:
            opponent.trajectories.complete(opponent_tid, termination_reason="ERROR")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--actor-seat", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run(args.seed, args.actor_seat)
