"""Offline Trajectory manifest for a frozen-continuation decision pilot."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import pilot_count
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID


SPEC_NAME = "eight-ball-step49-continuation-decision-v11"
PILOT_TRAIN_COUNT = 750
PILOT_TEST_COUNT = 75


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"} or not 0 <= task_id < pilot_count(split):
        raise ValueError("Decision task is outside its frozen source split")
    values = {
        "name": f"decision-v11-{split}-{task_id:06d}",
        "split": split,
        "run_command": (f"python -u -m decision_v11.harness --task-id {task_id} "
                        f"--split {split} --deployment-id {STEP49_DEPLOYMENT_ID}"),
        "env_vars": {SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        "tags": ["8-ball", "decision-v11", "one-actor-shot",
                 "frozen-step49-both-seats", "guarded-pooltool"],
    }
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec(*, train_count: int = PILOT_TRAIN_COUNT,
               test_count: int = PILOT_TEST_COUNT) -> BenchmarkSpec:
    """Build complete scenario cycles from the same frozen v10 pilot IDs."""
    if (train_count < 15 or test_count < 15 or
            train_count % 15 or test_count % 15 or
            train_count > pilot_count("train") or test_count > pilot_count("test")):
        raise ValueError("Pilot counts must contain complete 15-scenario cycles")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One fully controllable v3 shot in the guarded playable Pooltool "
            "game, followed by frozen step-49 play for both seats on the live "
            "league-v4 observation. A completed 80-shot-or-shorter match gives "
            "90% outcome plus 10% first-shot quality. Invalid frozen shots "
            "forfeit the side; transport, truncation, physics faults and "
            "unfinished continuations fail ungraded."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", train_count),
                                    ("test", test_count))
               for index in range(count)],
    )
