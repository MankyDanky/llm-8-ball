"""Offline Trajectory manifest for the stratified successor-reward shot spec."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from physics_v6.tasks import TEST_TARGETS, TRAIN_TARGETS


SPEC_NAME = "eight-ball-full-control-shots-v6"
TRAIN_COUNT = sum(TRAIN_TARGETS.values())
TEST_COUNT = sum(TEST_TARGETS.values())


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    limit = TRAIN_COUNT if split == "train" else TEST_COUNT
    if not 0 <= task_id < limit:
        raise ValueError("task_id is outside the frozen v6 split")
    values = dict(
        name=f"v6-shot-{split}-{task_id:06d}",
        split=split,
        run_command=(f"python -u -m physics_v6.harness --task-id {task_id} "
                     f"--split {split}"),
        tags=["8-ball", "physics-v6", "continuous-action", "strategy-reward"],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "24,000 stratified, reachable training tables and 1,200 new held-out "
            "tables. Full v3 shot controls and Pooltool game transitions, with "
            "successor-state cue-position and safety reward."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", TRAIN_COUNT), ("test", TEST_COUNT))
               for index in range(count)],
    )
