"""Pure Trajectory spec construction for the later league training stage."""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild


SPEC_NAME = "eight-ball-post-break-league-v4"
# Reuse the organization secret already verified by the direct-match spec.
OPPONENT_SECRET = "POOL_MATCH_ORG_KEY"


def task_spec(episode_id: int, split: str, *, opponent: str = "physics",
              deployment_id: str | None = None,
              search_simulations: int = 24) -> TaskSpec:
    if episode_id < 0 or split not in {"train", "test"}:
        raise ValueError("Invalid episode ID or split")
    if opponent not in {"physics", "frozen"}:
        raise ValueError("Opponent must be physics or frozen")
    if search_simulations < 1:
        raise ValueError("search_simulations must be positive")
    command = (f"python -u /app/league_v4/harness.py --episode-id {episode_id} "
               f"--split {split} --opponent {opponent}")
    env_vars = {}
    if opponent == "physics":
        command += f" --search-simulations {search_simulations}"
    else:
        if not deployment_id or not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
            raise ValueError("Frozen opponent needs a valid deployment ID")
        command += f" --deployment-id {deployment_id}"
        env_vars[OPPONENT_SECRET] = SecretRef(secret_ref=OPPONENT_SECRET)
    return TaskSpec(
        name=f"league-v4-{split}-{episode_id:05d}",
        split=split,
        run_command=command,
        env_vars=env_vars,
        tags=["8-ball", "league-v4", "full-match", opponent],
    )


def build_spec(*, train_games: int, test_games: int,
               opponent: str = "physics", deployment_id: str | None = None,
               search_simulations: int = 24) -> BenchmarkSpec:
    """Build a ready-to-upload spec object without creating cloud resources."""
    if train_games < 2 or test_games < 2 or train_games % 2 or test_games % 2:
        raise ValueError("Train/test game counts must be positive even seat pairs")
    if train_games > 1000 or test_games > 80:
        raise ValueError("Frozen openings cover at most 1000 train and 80 test games")
    tasks = [
        task_spec(index, split, opponent=opponent, deployment_id=deployment_id,
                  search_simulations=search_simulations)
        for split, count in (("train", train_games), ("test", test_games))
        for index in range(count)
    ]
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Full playable 8-ball games from varied legal post-break states, with exactly "
            "one trainable seat, alternating seats on paired openings, a fixed opponent, "
            "all shot controls, Pooltool physics, and win/loss-dominant reward."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )
