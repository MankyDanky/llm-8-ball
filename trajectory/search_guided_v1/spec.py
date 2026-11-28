"""Unsubmitted manifests for a private search-opponent full-game pilot."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import pilot_count
from search_guided_v1.harness import VERSION


TRAIN_SPEC_NAME = "eight-ball-private-search24-full-game-train-v1"
EVAL_SPEC_NAME = "eight-ball-private-search24-full-game-heldout-v1"
TRAIN_COUNT = 750
TEST_COUNT = 75
EXPLORATORY_TEST_COUNT = 15


def task_spec(task_id: int, split: str) -> TaskSpec:
    if (split not in ("train", "test") or type(task_id) is not int or
            not 0 <= task_id < pilot_count(split)):
        raise ValueError("Task is outside the frozen decision-v10 selection")
    return TaskSpec(
        name=f"private-search24-v1-{split}-{task_id:06d}",
        split=split,
        run_command=(f"python -u -m search_guided_v1.harness "
                     f"--task-id {task_id} --split {split}"),
        tags=["8-ball", VERSION, "full-v3-controls",
              "league-v4-observation", "guarded-pooltool"],
    )


def build_spec(*, purpose: str = "train") -> BenchmarkSpec:
    if pilot_count("train") != TRAIN_COUNT or pilot_count("test") != TEST_COUNT:
        raise RuntimeError("Frozen decision source count changed")
    if purpose not in ("train", "eval"):
        raise ValueError("Purpose must be train or eval")
    training = purpose == "train"
    return BenchmarkSpec(
        name=TRAIN_SPEC_NAME if training else EVAL_SPEC_NAME,
        description=(
            "One Qwen-controlled seat plays a complete guarded pool game "
            "against private 24-simulation search. Every Qwen turn uses the "
            "unchanged playable league-v4 observation and unrestricted v3 shot. "
            "A native completed-game win is the only reward; invalid actor "
            "JSON is a scored forfeit, while physics/search/cap failures are "
            "ungraded. The immutable v10 source has 750 train and 75 test "
            "states; test IDs 0-14 are exploratory and 15-74 are independent."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[
            task_spec(task_id, split)
            for split, count in (
                ("train", TRAIN_COUNT),
                ("test", EXPLORATORY_TEST_COUNT if training else TEST_COUNT),
            )
            for task_id in range(count)
        ],
    )
