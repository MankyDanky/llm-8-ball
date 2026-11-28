"""A full 8-ball game with one trainable seat and a fixed opponent.

Use as a later RL stage after the shot-level curriculum has produced a policy
that makes called pots. Both players use the browser game's Pooltool transitions.
Only the learner's turns are sent to the managed ``policy`` actor. The frozen
opponent uses a separate client/trajectory; the physics opponent uses no model.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from typing import Callable

from physics_v2.engine import legal_targets
from physics_v3.prompt import SYSTEM_PROMPT, render_prompt
from physics_v3.schema import ParsedShot, parse_shot
from play.server import Game

from league_v4.opponents import FrozenDeploymentOpponent, PhysicsSearchOpponent, Reply
from league_v4.openings import load_opening, TRAIN_SEED_BASE, TEST_SEED_BASE


MAX_SHOTS = 80
POLICY_TURN_TOKEN_CAP = 1024
SHAPING_WEIGHT = 0.08
Policy = Callable[[dict, str], Reply | str]


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: int
    split: str
    rack_seed: int
    actor_seat: int
    winner: int | None
    ending: str
    termination_reason: str
    shots: int
    actor_shots: int
    opponent_shots: int
    actor_fouls: int
    opponent_fouls: int
    actor_called_pots: int
    opponent_called_pots: int
    groups: tuple[str, str]
    opening_sha256: str | None
    actor_shot_quality: float
    outcome: float | None
    reward: float | None
    invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def episode_identity(episode_id: int, split: str) -> tuple[int, int]:
    """Pair both seats on each rack and keep train/test racks disjoint."""
    if episode_id < 0 or split not in {"train", "test"}:
        raise ValueError("Invalid episode ID or split")
    base = TRAIN_SEED_BASE if split == "train" else TEST_SEED_BASE
    return base + episode_id // 2, episode_id % 2


def new_game(episode_id: int, split: str) -> Game:
    seed, _ = episode_identity(episode_id, split)
    opening = load_opening(seed)
    game = Game()
    game.balls = opening["balls"]
    game.phase = "regular"
    game.placement = "none"
    game.groups = ["open", "open"]
    game.turn = 0
    game.opening_sha256 = opening["state_sha256"]
    return game


def observation(game: Game, shot_number: int) -> str:
    """Current Markov state plus both players' target groups and remaining balls."""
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


def _normalize_reply(reply: Reply | str) -> Reply:
    if isinstance(reply, Reply):
        return reply
    if isinstance(reply, str):
        return Reply(reply)
    raise TypeError("Policy must return Reply or JSON text")


def actor_shot_quality(task: dict, shot: ParsedShot, event: dict) -> float:
    """Small, rule-aligned shaping from the actual game transition."""
    if event["foul"]:
        return 0.0
    if "8" in event["pocketed"]:
        return 1.0
    if task["phase"] == "break":
        return min(0.50, 0.18 + 0.08 * len(set(event["pocketed"]) - {"cue"}))
    if event["called_pot"]:
        return 0.80
    if shot.intent == "safety":
        return 0.06
    return 0.08 if event["first_hit"] == shot.action.call_ball else 0.02


def match_reward(outcome: float, qualities: list[float]) -> tuple[float, float]:
    """Wins remain above every draw/loss; losses below every draw/win."""
    if outcome not in {0.0, 0.5, 1.0}:
        raise ValueError("Outcome must be loss, draw, or win")
    quality = sum(qualities) / len(qualities) if qualities else 0.5
    reward = (1.0 - SHAPING_WEIGHT) * outcome + SHAPING_WEIGHT * quality
    return round(reward, 6), round(quality, 6)


def _result(game: Game, episode_id: int, split: str, actor_seat: int,
            ending: str, termination_reason: str, qualities: list[float],
            invalid_action: str | None = None) -> EpisodeResult:
    winner = game.winner
    if termination_reason == "ENV_DONE":
        outcome = 1.0 if winner == actor_seat else 0.0 if winner is not None else 0.5
        reward, quality = match_reward(outcome, qualities)
    else:
        outcome, reward = None, None
        quality = round(sum(qualities) / len(qualities), 6) if qualities else 0.5
    history = game.history
    return EpisodeResult(
        episode_id=episode_id, split=split,
        rack_seed=episode_identity(episode_id, split)[0],
        actor_seat=actor_seat, winner=winner, ending=ending,
        termination_reason=termination_reason, shots=len(history),
        actor_shots=sum(item["player"] == actor_seat for item in history),
        opponent_shots=sum(item["player"] != actor_seat for item in history),
        actor_fouls=sum(bool(item["foul"]) for item in history
                        if item["player"] == actor_seat),
        opponent_fouls=sum(bool(item["foul"]) for item in history
                           if item["player"] != actor_seat),
        actor_called_pots=sum(bool(item["called_pot"]) for item in history
                              if item["player"] == actor_seat),
        opponent_called_pots=sum(bool(item["called_pot"]) for item in history
                                 if item["player"] != actor_seat),
        groups=tuple(game.groups),
        opening_sha256=getattr(game, "opening_sha256", None),
        actor_shot_quality=quality,
        outcome=outcome, reward=reward, invalid_action=invalid_action,
    )


def play_episode(episode_id: int, split: str, actor: Policy, opponent: Policy,
                 *, max_shots: int = MAX_SHOTS, game: Game | None = None) -> EpisodeResult:
    """Run one bounded game. Only the actor-seat calls can update policy weights."""
    if max_shots < 1:
        raise ValueError("max_shots must be positive")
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
        reply = _normalize_reply((actor if is_actor else opponent)(
            task, observation(game, shot_number)))
        if reply.finish_reason in {"length", "max_tokens"}:
            if is_actor:
                return _result(game, episode_id, split, actor_seat,
                               "actor_truncated", "TRUNCATION", qualities)
            # A deployment setup fault is not a playable loss for the learner.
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
        *, deployment_id: str | None = None, search_simulations: int = 24) -> None:
    """Managed Trajectory entrypoint; create exactly one trainable trajectory."""
    from trajectory import Client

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
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                x_trajectory_id=tid,
                max_tokens=POLICY_TURN_TOKEN_CAP,
            )
            choice = completion.choices[0]
            return Reply(choice.message.content or "", choice.finish_reason)

        result = play_episode(episode_id, split, actor, fixed)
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
    args = parser.parse_args()
    run(args.episode_id, args.split, args.opponent,
        deployment_id=args.deployment_id,
        search_simulations=args.search_simulations)
