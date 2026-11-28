"""Local-only Trajectory spec for frozen post-break safety and position states."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v4.selection import COUNTS, selected_ids, selected_state


SPEC_NAME = "eight-ball-diverse-postbreak-fullgame-hybrid-v4"


def task_spec(task_id: int, split: str, *, repeat_index: int = 0) -> TaskSpec:
    if type(repeat_index) is not int or repeat_index < 0:
        raise ValueError("repeat_index must be nonnegative")
    state = selected_state(task_id, split)
    return TaskSpec(
        name=f"diverse-v4-{split}-source-{task_id:04d}-repeat-{repeat_index:02d}",
        split=split,
        run_command=(f"python -u -m diverse_collection_v4.harness "
                     f"--task-id {task_id} --split {split} "
                     f"--repeat-index {repeat_index}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", "full-game-outcome", "prompt-v14",
              "post-break", f"scenario-{state['scenario']}",
              f"source-v1-{split}-{task_id:04d}",
              f"source-state-sha256-{state['state_sha256'][:32]}"],
    )


def build_spec(*, train_pairs: int = COUNTS["train"],
               test_pairs: int = COUNTS["test"],
               repeats: int = 1) -> BenchmarkSpec:
    """Take complete safety/position pairs while retaining original v1 IDs."""
    for split, pairs in (("train", train_pairs), ("test", test_pairs)):
        if type(pairs) is not int or not 1 <= pairs <= COUNTS[split]:
            raise ValueError(f"{split}_pairs must be in 1..{COUNTS[split]}")
    if type(repeats) is not int or not 1 <= repeats <= 32:
        raise ValueError("repeats must be in 1..32")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "One unrestricted playable v3 JSON shot under prompt-v14 public-state "
            "advice on frozen post-break safety and spin-position tables. "
            "The corrected v3 reward replays the shot with guarded Pooltool "
            "physics: first-shot fouls and invalid actions score zero, while "
            "clean shots receive 0.90 times the terminal winner after fixed "
            "24-simulation search plays both seats, plus 0.10 times physical "
            "tactical quality. Solver errors and the 40-shot follow-up cap "
            "are ungraded errors. Original v1 split, source index, and state "
            "hash are pinned; private witness actions stay outside the runtime. "
            "Repeated task names allow independent nonzero-temperature samples."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(task_id, split, repeat_index=repeat_index)
               for split, pairs in (("train", train_pairs), ("test", test_pairs))
               for task_id in selected_ids(split)[:2 * pairs]
               for repeat_index in range(repeats)],
    )
