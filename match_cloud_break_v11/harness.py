"""Paired varied-rack break matches using the guarded v8 game implementation.

Claude or GPT is the managed actor; the fixed Qwen deployment is the opponent.
Both seats receive the same system prompt and full-game observation on each
turn, and every move is applied by the playable Pooltool game implementation.
"""

from __future__ import annotations

import argparse
import json
import os

from trajectory import Client

from openings import load_opening
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game


MAX_SHOTS = 80


class IncompleteMatch(RuntimeError):
    """A model or environment limit stopped a fair full-game comparison."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def run(seed: int, actor_seat: int) -> None:
    deployment_id = os.environ["POOL_BOT_DEPLOYMENT_ID"]
    actor = Client()
    actor_tid = actor.trajectories.create().tid
    opponent = Client(api_key=os.environ["POOL_MATCH_ORG_KEY"])
    opponent_tid = None
    actor_complete = False
    opponent_complete = False
    try:
        deployment = opponent.deployments.retrieve(deployment_id)
        if deployment.status != "DEPLOYED":
            raise RuntimeError("Trained Qwen deployment is not ready")
        opponent_tid = opponent.trajectories.create().tid
        game = Game()
        opening = load_opening(seed)
        game.balls = opening["balls"]
        game.phase = "break"
        game.placement = "behind_line"
        game.groups = ["open", "open"]
        game.turn = 0
        game.winner = None
        game.last = None
        game.history = []
        ending = "shot_limit"
        invalid = None
        for shot_number in range(MAX_SHOTS):
            shooter = game.turn
            task = game.task()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": observation(game, shot_number)},
            ]
            if shooter == actor_seat:
                response = actor.chat.completions.create(
                    model="policy", messages=messages, x_trajectory_id=actor_tid,
                    temperature=0.0, top_p=1.0, max_tokens=4096,
                )
            else:
                response = opponent.deployments.create_chat_completion(
                    deployment_id, model=deployment.test_model_slug,
                    messages=messages, x_trajectory_id=opponent_tid,
                    disable_thinking=True, temperature=0.0, top_p=1.0,
                    max_tokens=4096,
                )
            choice = response.choices[0]
            if choice.finish_reason in {"length", "max_tokens"}:
                raise IncompleteMatch(
                    "TRUNCATION" if shooter == actor_seat else "ERROR",
                    "Actor output was truncated" if shooter == actor_seat
                    else "Qwen deployment output was truncated",
                )
            raw = choice.message.content or ""
            try:
                parsed = parse_shot(raw, task)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                game.winner = 1 - shooter
                ending = "invalid_actor_shot" if shooter == actor_seat else "invalid_qwen_shot"
                invalid = str(exc)
                break
            game.play(json.dumps({key: value for key, value in parsed.payload.items()
                                  if key != "intent"}), include_animation=False)
            if game.winner is not None:
                ending = "eight_ball"
                break

        result = (1.0 if game.winner == actor_seat else
                  0.0 if game.winner is not None else 0.5)
        last = game.last or {}
        first = game.history[0] if game.history else None
        terminal_shot = None
        if ending == "eight_ball":
            terminal_shot = {
                "player": last["player"],
                "phase_before": last["phase_before"],
                "foul": last["foul"],
                "scratch": last["scratch"],
                "early_eight": (last["phase_before"] != "break" and
                                "8" not in last["legal_targets_before"]),
                "called_eight": last["action"].get("call_ball") == "8",
                "first_hit": last["first_hit"],
                "pocketed": last["pocketed"],
            }
        summary = {
            "seed": seed, "actor_seat": actor_seat, "winner": game.winner,
            "opening": opening["opening"],
            "rack_sha256": opening["state_sha256"],
            "rack_geometry_sha256": opening["geometry_sha256"],
            "rack_parameters": opening["rack_parameters"],
            "first_attempt_phase": "break",
            "first_shot_phase": first["phase_before"] if first else None,
            "break_shooter": first["player"] if first else None,
            "break_pocketed": first["pocketed"] if first else [],
            "break_foul": bool(first["foul"]) if first else None,
            "break_first_hit": first["first_hit"] if first else None,
            "break_winner_after": first["winner_after"] if first else None,
            "ending": ending, "invalid": invalid, "shots": len(game.history),
            "groups": game.groups,
            "terminal_shot": terminal_shot,
            "actor_fouls": sum(item["foul"] for item in game.history
                               if item["player"] == actor_seat),
            "qwen_fouls": sum(item["foul"] for item in game.history
                              if item["player"] != actor_seat),
            "actor_called_pots": sum(item["called_pot"] for item in game.history
                                     if item["player"] == actor_seat),
            "qwen_called_pots": sum(item["called_pot"] for item in game.history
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
    except IncompleteMatch as exc:
        if not actor_complete:
            actor.trajectories.complete(actor_tid, termination_reason=exc.reason)
        if opponent_tid is not None and not opponent_complete:
            opponent.trajectories.complete(opponent_tid, termination_reason="ERROR")
        return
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
