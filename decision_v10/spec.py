"""Offline Trajectory manifest for a bounded one-decision pilot."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import pilot_count


SPEC_NAME = "eight-ball-fixed-continuation-decision-v10"
PILOT_TRAIN_COUNT = 750  # 50 examples from each of the 15 interleaved strata.
PILOT_TEST_COUNT = 75    # Five examples from each stratum; development only.


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"} or not 0 <= task_id < pilot_count(split):
        raise ValueError("Decision task is outside its source split")
    values = {
        "name": f"decision-v10-{split}-{task_id:06d}",
        "split": split,
        "run_command": (f"python -u -m decision_v10.harness "
                        f"--task-id {task_id} --split {split}"),
        "tags": ["8-ball", "decision-v10", "one-actor-shot", "guarded-pooltool"],
    }
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec(*, train_count: int = PILOT_TRAIN_COUNT,
               test_count: int = PILOT_TEST_COUNT) -> BenchmarkSpec:
    """Build only a budgeted prefix of the interleaved source dataset.

    A larger stage must be separately versioned and validated. The package
    does not submit this manifest or launch training on its own.
    """
    if (train_count < 15 or test_count < 15 or
            train_count % 15 or test_count % 15 or
            train_count > pilot_count("train") or test_count > pilot_count("test")):
        raise ValueError("Pilot counts must contain complete 15-scenario cycles")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One fully controllable v3 shot in the guarded playable Pooltool game, "
            "then at most 40 deterministic fixed-policy follow-up shots. "
            "Training grade is the completed continuation outcome with a 10% "
            "first-shot tie-breaker; capped continuations fail explicitly. "
            "Tasks sample 15 reachable-state strata without a sealed promotion gate."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", train_count), ("test", test_count))
               for index in range(count)],
    )
