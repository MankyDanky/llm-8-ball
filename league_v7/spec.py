"""Offline, paired 80-game v7 observation gate for a fixed v4 checkpoint.

Both specs use one Docker context and the same held-out v4 openings, seats,
opponent, parser, transitions, and reward. Only the learner prompt differs.
This module constructs specs; it never uploads or starts cloud work.
"""

from __future__ import annotations

import re

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from league_v4.openings import TEST_OPENINGS


SPEC_NAME = "eight-ball-post-break-league-v7-observation"
CONTROL_SPEC_NAME = "eight-ball-post-break-league-v7-v4-control"
OPPONENT_SECRET = "POOL_MATCH_ORG_KEY"
TEST_GAMES = 2 * TEST_OPENINGS
LEARNER_PROMPTS = ("v4", "v7")


def task_spec(episode_id: int, *, deployment_id: str,
              learner_prompt: str = "v7") -> TaskSpec:
    """Build one held-out game; adjacent IDs share an opening and swap seats."""
    if not 0 <= episode_id < TEST_GAMES:
        raise ValueError("episode_id is outside the 80 frozen v4 test games")
    if learner_prompt not in LEARNER_PROMPTS:
        raise ValueError(f"Unknown learner prompt {learner_prompt!r}")
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Frozen opponent needs a valid deployment ID")
    return TaskSpec(
        name=f"league-v7-test-{episode_id:05d}",
        split="test",
        run_command=(
            f"python -u /app/league_v7/harness.py --episode-id {episode_id} "
            f"--split test --opponent frozen --deployment-id {deployment_id} "
            f"--learner-prompt {learner_prompt}"
        ),
        env_vars={OPPONENT_SECRET: SecretRef(secret_ref=OPPONENT_SECRET)},
        tags=["8-ball", "league-v7", "full-match", "frozen", "prompt-gate",
              learner_prompt],
    )


def build_spec(*, deployment_id: str,
               learner_prompt: str = "v7") -> BenchmarkSpec:
    """Construct one test-only spec without creating remote resources."""
    if learner_prompt not in LEARNER_PROMPTS:
        raise ValueError(f"Unknown learner prompt {learner_prompt!r}")
    name = SPEC_NAME if learner_prompt == "v7" else CONTROL_SPEC_NAME
    return BenchmarkSpec(
        name=name,
        description=(
            "The 40 frozen v4 held-out post-break openings in both learner seats "
            "against the same frozen opponent, with v4 game rules, action parser, "
            "and match reward. Paired control and treatment specs use one runtime; "
            f"the learner sees the {learner_prompt} shot observation."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, deployment_id=deployment_id,
                         learner_prompt=learner_prompt)
               for i in range(TEST_GAMES)],
    )


def build_pair(*, deployment_id: str) -> tuple[BenchmarkSpec, BenchmarkSpec]:
    """Return (v4 control, v7 treatment) for one checkpoint and runtime."""
    return (build_spec(deployment_id=deployment_id, learner_prompt="v4"),
            build_spec(deployment_id=deployment_id, learner_prompt="v7"))
