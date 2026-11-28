"""Independent paired full-game gate for a preselected decision-v11 checkpoint."""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_game_gate_v13.openings import TEST_OPENINGS, verify_openings
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT


SPEC_NAME = "eight-ball-decision-full-game-gate-v13"
TEST_GAMES = TEST_OPENINGS * 2
SECRET_NAME = "POOL_MATCH_ORG_KEY"


def task_spec(episode_id: int, *, deployment_id: str = DEFAULT_STEP49_DEPLOYMENT) -> TaskSpec:
    if not 0 <= episode_id < TEST_GAMES:
        raise ValueError("Gate episode outside the complete paired cohort")
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Invalid frozen step-49 deployment ID")
    return TaskSpec(
        name=f"decision-game-gate-v13-test-{episode_id:05d}", split="test",
        run_command=(f"python -u -m decision_game_gate_v13.harness --episode-id {episode_id} "
                     f"--deployment-id {deployment_id}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "decision-game-gate-v13", "full-match", "fresh-holdout"],
    )


def build_spec(*, deployment_id: str = DEFAULT_STEP49_DEPLOYMENT) -> BenchmarkSpec:
    verify_openings()
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Independent guarded Pooltool eight-ball evaluation on 400 fresh "
            "post-break openings in both seats against the fixed step-49 "
            "opponent. V4 observation, full v3 shot controls, playable rules, "
            "and native game reward are unchanged. The checkpoint pair is "
            "selected before evaluation; there are no training tasks."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(episode_id, deployment_id=deployment_id)
               for episode_id in range(TEST_GAMES)],
    )
