"""Versioned full-game curriculum with a replaceable frozen champion.

The default champion is the playable step-49 checkpoint. Its separate slot
permits iterative frozen-snapshot self-play after a candidate earns promotion;
the held-out opponent and opening identities remain fixed for comparison.
"""

from __future__ import annotations

import random
import re
from functools import lru_cache

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from league_v4.openings import TEST_OPENINGS, TRAIN_OPENINGS
from league_v8.spec import (DEFAULT_STEP49_DEPLOYMENT,
                            DEFAULT_STEP150_DEPLOYMENT)


SPEC_NAME = "eight-ball-strategic-league-v9"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
TRAIN_GAMES = TRAIN_OPENINGS * 2
TEST_GAMES = TEST_OPENINGS * 2
ASSIGNMENT_SEED = 20261127
DEFAULT_CHAMPION_DEPLOYMENT = DEFAULT_STEP49_DEPLOYMENT


@lru_cache(maxsize=1)
def train_opponents() -> tuple[str, ...]:
    """Balanced by opening: step49, step150, current champion, and search."""
    if TRAIN_OPENINGS % 4:
        raise ValueError("Training openings must divide evenly into four buckets")
    assignments = [choice for choice in
                   ("step49", "step150", "champion", "physics")
                   for _ in range(TRAIN_OPENINGS // 4)]
    random.Random(ASSIGNMENT_SEED).shuffle(assignments)
    return tuple(assignments)


def opponent_for_episode(episode_id: int, split: str) -> str:
    limit = TRAIN_GAMES if split == "train" else TEST_GAMES if split == "test" else 0
    if not 0 <= episode_id < limit:
        raise ValueError("Episode outside frozen train/test split")
    return train_opponents()[episode_id // 2] if split == "train" else "step49"


def _deployment_id(choice: str, step49: str, step150: str,
                   champion: str) -> str:
    deployment = {"step49": step49, "step150": step150,
                  "champion": champion}[choice]
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment):
        raise ValueError(f"Invalid deployment ID for {choice}")
    return deployment


def task_spec(episode_id: int, split: str, *,
              step49_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT,
              step150_deployment_id: str = DEFAULT_STEP150_DEPLOYMENT,
              champion_deployment_id: str = DEFAULT_CHAMPION_DEPLOYMENT,
              search_simulations: int = 24) -> TaskSpec:
    if search_simulations < 1:
        raise ValueError("search_simulations must be positive")
    choice = opponent_for_episode(episode_id, split)
    command = (f"python -u -m league_v9.harness --episode-id {episode_id} "
               f"--split {split} ")
    if choice == "physics":
        command += f"--opponent physics --search-simulations {search_simulations}"
        env_vars = {}
    else:
        deployment = _deployment_id(choice, step49_deployment_id,
                                    step150_deployment_id,
                                    champion_deployment_id)
        command += f"--opponent frozen --deployment-id {deployment}"
        env_vars = {SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)}
    return TaskSpec(
        name=f"league-v9-{split}-{episode_id:05d}",
        split=split, run_command=command, env_vars=env_vars,
        tags=["8-ball", "league-v9", "full-match", f"opponent-{choice}"],
    )


def build_spec(*, train_games: int = TRAIN_GAMES,
               test_games: int = TEST_GAMES,
               step49_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT,
               step150_deployment_id: str = DEFAULT_STEP150_DEPLOYMENT,
               champion_deployment_id: str = DEFAULT_CHAMPION_DEPLOYMENT,
               search_simulations: int = 24) -> BenchmarkSpec:
    if (train_games < 2 or test_games < 2 or
            train_games > TRAIN_GAMES or test_games > TEST_GAMES or
            train_games % 2 or test_games % 2):
        raise ValueError("Game counts need complete seat pairs within frozen openings")
    for choice in ("step49", "step150", "champion"):
        _deployment_id(choice, step49_deployment_id,
                       step150_deployment_id, champion_deployment_id)
    tasks = [task_spec(i, split,
                       step49_deployment_id=step49_deployment_id,
                       step150_deployment_id=step150_deployment_id,
                       champion_deployment_id=champion_deployment_id,
                       search_simulations=search_simulations)
             for split, count in (("train", train_games), ("test", test_games))
             for i in range(count)]
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Guarded Pooltool eight-ball games with the full v3 shot controls, "
            "v4 observation and rules, paired post-break openings, and 80% "
            "terminal outcome plus 20% successor-state quality. Training "
            "uses step49, step150, current frozen champion, and physics search "
            "in equal opening buckets; held-out games use fixed step49."
        ),
        runtime=DockerfileBuild("Dockerfile"), tasks=tasks,
    )
