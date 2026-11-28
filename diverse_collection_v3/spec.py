"""Offline Trajectory manifest for the game-outcome hybrid shot pilot."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v1.dataset import count, load_state


SPEC_NAME = "eight-ball-diverse-fullgame-hybrid-v3"


def task_spec(task_id: int, split: str, *, repeat_index: int = 0) -> TaskSpec:
    if (split not in {"train", "test"} or type(task_id) is not int or
            not 0 <= task_id < count(split)):
        raise ValueError("Task outside the frozen diverse-collection split")
    if type(repeat_index) is not int or repeat_index < 0:
        raise ValueError("repeat_index must be nonnegative")
    state = load_state(task_id, split)
    return TaskSpec(
        name=f"diverse-v3-{split}-{task_id:04d}-repeat-{repeat_index:02d}",
        split=split,
        run_command=(f"python -u -m diverse_collection_v3.harness "
                     f"--task-id {task_id} --split {split} "
                     f"--repeat-index {repeat_index}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", "full-game-outcome", "prompt-v13",
              f"scenario-{state['scenario']}"],
    )


def build_spec(*, train_count: int | None = None,
               test_count: int | None = None,
               repeats: int = 1) -> BenchmarkSpec:
    """Preserve source IDs and balanced three-scenario cycles for any pilot."""
    available = {split: count(split) for split in ("train", "test")}
    requested = {
        "train": available["train"] if train_count is None else train_count,
        "test": available["test"] if test_count is None else test_count,
    }
    if any(type(n) is not int or n < 3 or n % 3 or n > available[split]
           for split, n in requested.items()):
        raise ValueError("Each count must be a complete three-scenario cycle")
    if type(repeats) is not int or not 1 <= repeats <= 32:
        raise ValueError("repeats must be in 1..32")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One unrestricted playable v3 JSON shot from prompt-v13's public-state "
            "observation, replayed through guarded Pooltool physics. A fixed "
            "24-simulation search policy plays both seats to a winner (40 follow-up "
            "shot cap). Native grade is 0.90 times game win plus 0.10 times physical "
            "tactical quality for legal first shots. First-shot fouls and "
            "invalid JSON score zero without a follow-up search; "
            "solver or cap failures are ungraded errors. Frozen train/test "
            "tasks interleave fresh breaks, "
            "reachable defensive tables, and spin-position tables. Private "
            "selection witnesses are excluded from the runtime. Repeated "
            "task names may request independent model samples on the same state; "
            "use nonzero sampling temperature for a within-state signal gate."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split, repeat_index=repeat_index)
               for split, n in requested.items() for index in range(n)
               for repeat_index in range(repeats)],
    )
