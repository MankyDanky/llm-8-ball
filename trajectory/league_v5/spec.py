"""Offline versioned spec for v5 learner observations on v4 league games."""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from league_v4.openings import TEST_OPENINGS, TRAIN_OPENINGS


SPEC_NAME = "eight-ball-post-break-league-v5-prompt"
OPPONENT_SECRET = "POOL_MATCH_ORG_KEY"
TRAIN_GAMES = 2 * TRAIN_OPENINGS
TEST_GAMES = 2 * TEST_OPENINGS


def task_spec(episode_id: int, split: str, *, opponent: str = "physics",
              deployment_id: str | None = None,
              search_simulations: int = 24) -> TaskSpec:
    limit = TRAIN_GAMES if split == "train" else TEST_GAMES if split == "test" else 0
    if not 0 <= episode_id < limit:
        raise ValueError("episode_id is outside the frozen league_v4 split")
    if opponent not in {"physics", "frozen"}:
        raise ValueError("Opponent must be physics or frozen")
    if search_simulations < 1:
        raise ValueError("search_simulations must be positive")
    command = (f"python -u /app/league_v5/harness.py --episode-id {episode_id} "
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
        name=f"league-v5-{split}-{episode_id:05d}",
        split=split,
        run_command=command,
        env_vars=env_vars,
        tags=["8-ball", "league-v5", "full-match", opponent, "prompt-ablation"],
    )


def build_spec(*, opponent: str = "physics", deployment_id: str | None = None,
               search_simulations: int = 24) -> BenchmarkSpec:
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Exact 500 train and 40 held-out v4 post-break openings in both seats; "
            "unchanged Pooltool rules, action parser, opponent and game-outcome "
            "reward; only learner observations use the v5 shot prompt."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, split, opponent=opponent,
                         deployment_id=deployment_id,
                         search_simulations=search_simulations)
               for split, count in (("train", TRAIN_GAMES), ("test", TEST_GAMES))
               for i in range(count)],
    )
