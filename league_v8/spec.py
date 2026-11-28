"""Reproducible opponent mixture for complete 8-ball games.

Every opening is played from both learner seats against the same opponent.
Training opponents are shuffled with a fixed seed independently of rack seed;
held-out games retain a fixed step-49 opponent for an interpretable win gate.
"""

from __future__ import annotations

import random
import re
from functools import lru_cache

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from league_v4.openings import TRAIN_OPENINGS, TEST_OPENINGS


SPEC_NAME = "eight-ball-mixed-opponent-league-v8"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
TRAIN_GAMES = TRAIN_OPENINGS * 2
TEST_GAMES = TEST_OPENINGS * 2
ASSIGNMENT_SEED = 20261126
DEFAULT_STEP49_DEPLOYMENT = "dpy_03a842c9aa154fc48ab6e6334adb1896"
DEFAULT_STEP150_DEPLOYMENT = "dpy_985a08d1b4364e8a88cc9fe3659bc532"


@lru_cache(maxsize=1)
def train_opponents() -> tuple[str, ...]:
    """Exactly 50% step49, 25% step150, and 25% physics by opening."""
    if TRAIN_OPENINGS % 4:
        raise ValueError("Training opening count must divide evenly into four parts")
    assignments = (["step49"] * (TRAIN_OPENINGS // 2) +
                   ["step150"] * (TRAIN_OPENINGS // 4) +
                   ["physics"] * (TRAIN_OPENINGS // 4))
    random.Random(ASSIGNMENT_SEED).shuffle(assignments)
    return tuple(assignments)


def opponent_for_episode(episode_id: int, split: str) -> str:
    limit = TRAIN_GAMES if split == "train" else TEST_GAMES if split == "test" else 0
    if not 0 <= episode_id < limit:
        raise ValueError("Episode outside the frozen train/test split")
    return train_opponents()[episode_id // 2] if split == "train" else "step49"


def _deployment_id(choice: str, step49: str, step150: str) -> str:
    deployment = step49 if choice == "step49" else step150
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment):
        raise ValueError(f"Invalid deployment ID for {choice}")
    return deployment


def task_spec(episode_id: int, split: str, *,
              step49_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT,
              step150_deployment_id: str = DEFAULT_STEP150_DEPLOYMENT,
              search_simulations: int = 24) -> TaskSpec:
    if search_simulations < 1:
        raise ValueError("search_simulations must be positive")
    choice = opponent_for_episode(episode_id, split)
    command = (f"python -u -m league_v8.harness --episode-id {episode_id} "
               f"--split {split} ")
    if choice == "physics":
        command += f"--opponent physics --search-simulations {search_simulations}"
        env_vars = {}
    else:
        deployment = _deployment_id(choice, step49_deployment_id,
                                    step150_deployment_id)
        command += f"--opponent frozen --deployment-id {deployment}"
        env_vars = {SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)}
    return TaskSpec(
        name=f"league-v8-{split}-{episode_id:05d}",
        split=split, run_command=command, env_vars=env_vars,
        tags=["8-ball", "league-v8", "full-match", f"opponent-{choice}"],
    )


def build_spec(*, train_games: int = TRAIN_GAMES,
               test_games: int = TEST_GAMES,
               step49_deployment_id: str = DEFAULT_STEP49_DEPLOYMENT,
               step150_deployment_id: str = DEFAULT_STEP150_DEPLOYMENT,
               search_simulations: int = 24) -> BenchmarkSpec:
    if (train_games < 2 or test_games < 2 or
            train_games > TRAIN_GAMES or test_games > TEST_GAMES or
            train_games % 2 or test_games % 2):
        raise ValueError("Game counts need positive, complete seat pairs within frozen openings")
    # Validate both references even if a reduced smoke spec selects no step150 task.
    _deployment_id("step49", step49_deployment_id, step150_deployment_id)
    _deployment_id("step150", step49_deployment_id, step150_deployment_id)
    tasks = [task_spec(i, split,
                       step49_deployment_id=step49_deployment_id,
                       step150_deployment_id=step150_deployment_id,
                       search_simulations=search_simulations)
             for split, count in (("train", train_games), ("test", test_games))
             for i in range(count)]
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Playable Pooltool 8-ball full games on the v4 prompt, actions, rules, "
            "reward, and disjoint paired openings. V8 skips separating cushion "
            "events that cannot exert a physical impulse, and excludes them from "
            "rail scoring. Training uses a deterministic "
            "50/25/25 mixture of step49, step150, and physics opponents; held-out "
            "games use the fixed step49 opponent."
        ),
        runtime=DockerfileBuild("Dockerfile"), tasks=tasks,
    )
