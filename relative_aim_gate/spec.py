"""Same 80 post-break test games, seats, and guarded runtime for both variants."""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from league_v4.openings import TEST_OPENINGS


TEST_GAMES = 2 * TEST_OPENINGS
OPPONENT_SECRET = "POOL_MATCH_ORG_KEY"
VARIANTS = ("control", "relative")
SPEC_NAMES = {
    "control": "eight-ball-relative-aim-v8-control",
    "relative": "eight-ball-relative-aim-treatment",
}


def task_spec(episode_id: int, variant: str, deployment_id: str) -> TaskSpec:
    if not 0 <= episode_id < TEST_GAMES:
        raise ValueError("episode_id is outside 80 held-out games")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Frozen opponent needs a valid deployment ID")
    return TaskSpec(
        name=f"relative-aim-test-{episode_id:05d}", split="test",
        run_command=(
            f"python -u -m relative_aim_gate.harness --episode-id {episode_id} "
            f"--variant {variant} --deployment-id {deployment_id}"
        ),
        env_vars={OPPONENT_SECRET: SecretRef(secret_ref=OPPONENT_SECRET)},
        tags=["8-ball", "relative-aim-gate", "full-match", "guarded-v8", variant],
    )


def build_spec(variant: str, deployment_id: str) -> BenchmarkSpec:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}")
    return BenchmarkSpec(
        name=SPEC_NAMES[variant],
        description=(
            "40 frozen v4 post-break test openings in both learner seats versus "
            "the same step-49 opponent on guarded v8 physics. Both variants use "
            "the v4 rules, reward and full physical action. Only the learner's "
            "optional relative pot angle differs."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, variant, deployment_id) for i in range(TEST_GAMES)],
    )
