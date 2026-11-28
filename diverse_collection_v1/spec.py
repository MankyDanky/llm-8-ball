"""Offline Trajectory spec; importing/building does not submit a cloud run."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v1.dataset import count, load_state


SPEC_NAME = "eight-ball-diverse-shot-collector-v1"


def task_spec(task_id: int, split: str) -> TaskSpec:
    if split not in {"train", "test"} or type(task_id) is not int or not 0 <= task_id < count(split):
        raise ValueError("Task outside frozen collector split")
    return TaskSpec(
        name=f"diverse-v1-{split}-{task_id:04d}",
        split=split,
        run_command=(f"python -u -m diverse_collection_v1.harness "
                     f"--task-id {task_id} --split {split}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", f"scenario-{load_state(task_id, split)['scenario']}"],
    )


def build_spec(*, train_count: int | None = None,
               test_count: int | None = None) -> BenchmarkSpec:
    """Complete three-task cycles keep short pilots scenario-balanced."""
    available = {split: count(split) for split in ("train", "test")}
    requested = {"train": available["train"] if train_count is None else train_count,
                 "test": available["test"] if test_count is None else test_count}
    if any(type(n) is not int or n < 3 or n % 3 or n > available[split]
           for split, n in requested.items()):
        raise ValueError("Each split count must be a full three-scenario cycle within frozen rows")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One native policy response using the unchanged playable full-v3 JSON controls "
            "and league-v4 observation, replayed through guarded Game.play. Distinct "
            "fresh-rack breaks, witness-backed reachable safety-needed positions, and "
            "witness-backed spin position plays are interleaved. Reward >=.78 requires "
            "a legal physically useful break, a legal win, a clean defensive turnover "
            "that reduces opponent direct-pot opportunity, or a retained called pot "
            "whose side spin improves the next direct-pot opportunity >=.15 versus "
            "the otherwise identical zero-side-spin replay. Intent or nonzero spin "
            "alone has no bonus. One-shot opportunities are proxies, not full-game wins."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, n in requested.items() for index in range(n)],
    )
