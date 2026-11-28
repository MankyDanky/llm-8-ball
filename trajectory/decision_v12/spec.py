"""Offline Trajectory manifest for the denser frozen-continuation pilot."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import pilot_count
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID


SPEC_NAME = "eight-ball-step49-dense-decision-v12"
PILOT_TRAIN_COUNT = 750
PILOT_TEST_COUNT = 75


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"} or not 0 <= task_id < pilot_count(split):
        raise ValueError("Decision task is outside its frozen source split")
    values = {
        "name": f"decision-v12-{split}-{task_id:06d}",
        "split": split,
        "run_command": (f"python -u -m decision_v12.harness --task-id {task_id} "
                        f"--split {split} --deployment-id {STEP49_DEPLOYMENT_ID}"),
        "env_vars": {SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        "tags": ["8-ball", "decision-v12", "one-actor-shot",
                 "frozen-step49-both-seats", "guarded-pooltool",
                 "dense-successor-reward"],
    }
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec(*, train_count: int = PILOT_TRAIN_COUNT,
               test_count: int = PILOT_TEST_COUNT) -> BenchmarkSpec:
    """Reuse the immutable v10 selection with complete scenario cycles."""
    if (train_count < 15 or test_count < 15 or
            train_count % 15 or test_count % 15 or
            train_count > pilot_count("train") or test_count > pilot_count("test")):
        raise ValueError("Pilot counts must contain complete 15-scenario cycles")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One fully controllable v3 shot in the guarded playable Pooltool "
            "game, followed by frozen step-49 play for both seats using the "
            "current league-v4 observation. Invalid or foul actor shots score "
            "zero; a legal actor 8-ball win scores one. Other completed games "
            "score 75% outcome plus 25% league-v9 transition quality, measured "
            "on the actor's immediate physical successor before continuation. "
            "Transport, truncation, physics faults and unfinished continuations "
            "are ungraded."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", train_count),
                                    ("test", test_count))
               for index in range(count)],
    )
