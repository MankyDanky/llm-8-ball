"""Evaluation-only 100-rack, two-seat varied-break full-game benchmark."""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_game_break_gate_v13.openings import TEST_OPENINGS, verify_openings
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT


SPEC_NAME = "eight-ball-decision-varied-break-gate-v13"
TEST_GAMES = TEST_OPENINGS * 2
SECRET_NAME = "POOL_MATCH_ORG_KEY"


def task_spec(episode_id: int, *, deployment_id: str = DEFAULT_STEP49_DEPLOYMENT) -> TaskSpec:
    if type(episode_id) is not int or not 0 <= episode_id < TEST_GAMES:
        raise ValueError("Episode outside the complete varied-break pairs")
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Invalid frozen step-49 deployment ID")
    return TaskSpec(
        name=f"decision-game-break-gate-v13-test-{episode_id:05d}", split="test",
        run_command=(f"python -u -m decision_game_break_gate_v13.harness --episode-id {episode_id} "
                     f"--deployment-id {deployment_id}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "decision-game-break-gate-v13", "full-match", "varied-rack", "evaluation-only"],
    )


def build_spec(*, deployment_id: str = DEFAULT_STEP49_DEPLOYMENT) -> BenchmarkSpec:
    verify_openings()
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Evaluation only: guarded Pooltool full games from 100 deterministic, "
            "legal, physically varied break racks in both learner seats against "
            "the frozen step-49 opponent. Shared playable rack generator, v4 "
            "observation/rules, full v3 action controls, and native match reward. "
            "The pilot candidate is frozen by the primary v13 game gate before "
            "this secondary evaluation. No training tasks or candidate selection."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(episode_id, deployment_id=deployment_id)
               for episode_id in range(TEST_GAMES)],
    )
