"""Full-game learner against frozen snapshots and a physics search opponent.

The game loop, full-control shot parser, turn rules, and guarded Pooltool
transitions are inherited from the proven v4/v8 harness. Only the scalar
training reward and its shot-quality diagnostics change here.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace

from trajectory import Client

from league_v4.harness import (EpisodeResult, Policy, episode_identity,
                               play_episode as play_v4_episode)
from league_v4.openings import load_opening
from league_v4.opponents import FrozenDeploymentOpponent, PhysicsSearchOpponent, Reply
from league_v9.reward import match_reward, transition_quality
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game


POLICY_TURN_TOKEN_CAP = 1024


class QualityRecordingGame(Game):
    """Capture actor shot quality after the exact playable Game.play call."""

    def __init__(self, actor_seat: int):
        if actor_seat not in (0, 1):
            raise ValueError("actor_seat must be 0 or 1")
        super().__init__()
        self.actor_seat = actor_seat
        self.quality_records: list[dict] = []

    def play(self, raw: str, *, include_animation: bool = True) -> dict:
        before = self.task()
        shooter = self.turn
        state = super().play(raw, include_animation=include_animation)
        if shooter == self.actor_seat:
            intent = ("break" if before["phase"] == "break" else
                      "pot" if self.last["action"].get("call_ball") else "safety")
            quality, details = transition_quality(before, self, self.last, intent)
            self.quality_records.append({"quality": quality, **details})
        return state


def new_game(episode_id: int, split: str) -> QualityRecordingGame:
    """Load the same frozen post-break table and learner seat as v4/v8."""
    seed, actor_seat = episode_identity(episode_id, split)
    opening = load_opening(seed)
    game = QualityRecordingGame(actor_seat)
    game.balls = opening["balls"]
    game.phase = "regular"
    game.placement = "none"
    game.groups = ["open", "open"]
    game.turn = 0
    game.opening_sha256 = opening["state_sha256"]
    return game


def play_episode(episode_id: int, split: str, actor: Policy, opponent: Policy,
                 *, max_shots: int = 80,
                 game: QualityRecordingGame | None = None) -> EpisodeResult:
    """Play one native game and replace only v4's weak scalar reward."""
    game = game if game is not None else new_game(episode_id, split)
    if game.actor_seat != episode_identity(episode_id, split)[1]:
        raise ValueError("Quality recorder has the wrong learner seat")
    result = play_v4_episode(episode_id, split, actor, opponent,
                             max_shots=max_shots, game=game)
    if result.ending == "invalid_actor_shot":
        game.quality_records.append({"quality": 0.0, "kind": "invalid_actor_shot",
                                     "successor_opportunity": None})
    qualities = [item["quality"] for item in game.quality_records]
    if result.termination_reason == "ENV_DONE":
        assert result.outcome is not None
        reward, quality = match_reward(result.outcome, qualities)
    else:
        reward = None
        quality = round(sum(qualities) / len(qualities), 6) if qualities else 0.5
    return replace(result, reward=reward, actor_shot_quality=quality)


def run(episode_id: int, split: str, opponent_kind: str, *,
        deployment_id: str | None = None, search_simulations: int = 24) -> None:
    """Managed Trajectory entrypoint; only actor shots use the trainable policy."""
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

        game = new_game(episode_id, split)
        result = play_episode(episode_id, split, actor, fixed, game=game)
        if result.termination_reason == "ENV_DONE":
            explanation = result.summary() | {
                "reward_version": "league-v9-strategic-20pct",
                "actor_quality_records": game.quality_records,
            }
            client.trajectories.log_reward(
                tid, name="league_v9_reward", value=result.reward,
                explanation=json.dumps(explanation, separators=(",", ":")),
            )
            client.trajectories.log_reward(
                tid, name="league_v9_match_outcome", value=result.outcome,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--opponent", choices=("physics", "frozen"), required=True)
    parser.add_argument("--deployment-id")
    parser.add_argument("--search-simulations", type=int, default=24)
    args = parser.parse_args()
    run(args.episode_id, args.split, args.opponent,
        deployment_id=args.deployment_id,
        search_simulations=args.search_simulations)


if __name__ == "__main__":
    main()
