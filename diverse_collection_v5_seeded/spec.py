"""Pinned 8-table, four-seed-per-table native Trajectory mini-screen."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v5.selection import selected_state
from diverse_collection_v5_seeded.prompt import presentation_seed


SPEC_NAME = "eight-ball-broad-v5-seeded-presentation-mini-v1"
# Frozen before a paid evaluation: source identity, split, and prior foul count.
PINNED = (
    ("train", "v6", 5205, "broad_open", 0),
    ("train", "v6", 8350, "bih_solids", 0),
    ("train", "v6", 852, "hard_no_clear", 4),
    ("train", "v6", 2399, "break", 0),
    ("test", "v6", 2, "broad_stripes", 0),
    ("test", "v6", 11, "bih_stripes", 0),
    ("test", "v6", 21, "last1_stripes", 0),
    ("test", "v6", 14, "break", 0),
)
REPEATS = tuple(range(4))


def pinned_state(split: str, source: str, source_id: int) -> dict:
    row = next((row for row in PINNED if row[:3] == (split, source, source_id)), None)
    if row is None:
        raise ValueError("Task is outside the pinned seeded mini-screen")
    state = selected_state(source, source_id, split)
    if state["scenario"] != row[3]:
        raise ValueError("Pinned seeded scenario changed")
    return state


def task_spec(split: str, source: str, source_id: int, repeat_index: int) -> TaskSpec:
    state = pinned_state(split, source, source_id)
    seed = presentation_seed(state["state_sha256"], repeat_index)
    return TaskSpec(
        name=f"seedv5-{split}-{source}-{source_id:06d}-repeat-{repeat_index:02d}",
        split=split,
        run_command=(f"python -u -m diverse_collection_v5_seeded.harness "
                     f"--source {source} --task-id {source_id} --split {split} "
                     f"--repeat-index {repeat_index}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", "fixed-full-game-continuation", "prompt-v14-seeded",
              f"source-{source}", f"source-id-{source_id}",
              f"scenario-{state['scenario']}",
              f"public-state-sha256-{state['state_sha256'][:24]}",
              f"presentation-seed-{seed[:24]}"],
    )


def build_spec() -> BenchmarkSpec:
    tasks = [task_spec(split, source, source_id, repeat_index)
             for split, source, source_id, _, _ in PINNED
             for repeat_index in REPEATS]
    if len(tasks) != 32 or len({task.name for task in tasks}) != 32:
        raise ValueError("Seeded mini-screen must contain 32 unique tasks")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Eight pinned public v6 pool tables, each with four deterministic "
            "presentation seeds. The v4 table facts, v14 physically checked "
            "shot examples, unrestricted v3 JSON shot controls, exact guarded "
            "Game.play physics, and v5 90% terminal/10% tactical reward are "
            "unchanged. Only optional example order and exploration cue rotate. "
            "The public state SHA and repeat index determine each seed. This "
            "bounded signal screen alone does not authorize training."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )
