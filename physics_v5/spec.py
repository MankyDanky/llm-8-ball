"""Offline Trajectory spec for a paired prompt A/B on the exact v4 shot states."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild


SPEC_NAME = "eight-ball-full-control-shots-v5"
TRAIN_COUNT = 12_000
TEST_COUNT = 300


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    limit = TRAIN_COUNT if split == "train" else TEST_COUNT
    if not 0 <= task_id < limit:
        raise ValueError("task_id is outside the frozen v4 split")
    values = dict(
        name=f"v5-shot-{split}-{task_id:06d}",
        split=split,
        run_command=(f"python -u -m physics_v5.harness --task-id {task_id} "
                     f"--split {split}"),
        tags=["8-ball", "physics-v5", "continuous-action", "prompt-ablation"],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Exact v4 train/test shot states, v3 full-control action and reward, "
            "with canonical balls and physically plausible advisory geometry."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, split)
               for split, count in (("train", TRAIN_COUNT), ("test", TEST_COUNT))
               for i in range(count)],
    )
