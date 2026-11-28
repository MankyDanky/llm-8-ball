"""Versioned strategic-shot spec with guarded physics and full v3 actions."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from physics_v6.spec import TEST_COUNT, TRAIN_COUNT


SPEC_NAME = "eight-ball-full-control-strategic-shots-v9"


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    limit = TRAIN_COUNT if split == "train" else TEST_COUNT
    if not 0 <= task_id < limit:
        raise ValueError("task_id is outside the frozen v9 split")
    values = dict(
        name=f"v9-shot-{split}-{task_id:06d}",
        split=split,
        run_command=(f"python -u -m physics_v6.harness --task-id {task_id} "
                     f"--split {split}"),
        tags=["8-ball", "physics-v9", "continuous-action", "strategy-reward", "guarded"],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "24,000 varied, reachable strategic training shots and 1,200 new held-out "
            "shots. The unchanged v3 prompt and full physical controls feed the v6 "
            "successor-position and defensive-safety reward. The v8 guard removes "
            "separating cushion detections without changing approaching contacts."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", TRAIN_COUNT), ("test", TEST_COUNT))
               for index in range(count)],
    )
