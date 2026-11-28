"""Fixed-prompt v19 Qwen GSPO pilot with unrestricted v3 physical controls."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v19_train.selection import manifest
from diverse_collection_v18_signal.protocol import PROFILES


def task_name(profile: str, row: dict, repeat_index: int) -> str:
    return (f"v19-train-{profile}-{row['split']}-{row['source']}-"
            f"{row['source_task_id']:06d}-repeat-{repeat_index:02d}")


def task_spec(profile: str, row: dict, repeat_index: int) -> TaskSpec:
    if profile not in PROFILES or not 0 <= repeat_index < row["repeats"]:
        raise ValueError("Invalid v19 train task identity")
    return TaskSpec(
        name=task_name(profile, row, repeat_index), split=row["split"],
        run_command=("python -u -m diverse_collection_v19_train.harness "
                     f"--profile {profile} --split {row['split']} "
                     f"--source {row['source']} --task-id {row['source_task_id']} "
                     f"--repeat-index {repeat_index}"),
        tags=["8-ball", "v3-full-control", "one-actor-shot", "exact-live-prompt",
              "v19-dual-continuation",
              "guarded-playable-physics", "v5-terminal-tactical-reward",
              f"profile-{profile}", f"scenario-{row['scenario']}",
              f"role-{row['role']}", f"source-id-{row['source_task_id']}",
              f"public-state-{row['state_sha256'][:24]}"],
    )


def build_spec(profile: str) -> BenchmarkSpec:
    if profile not in PROFILES:
        raise ValueError("Select a v17 exact-live profile")
    rows = manifest()["rows"]
    tasks = [task_spec(profile, row, repeat_index)
             for row in rows for repeat_index in range(row["repeats"])]
    if len({task.name for task in tasks}) != len(tasks):
        raise ValueError("Duplicate v19 weighted task names")
    if len([task for task in tasks if task.split == "test"]) != 72:
        raise ValueError("Pilot development split must contain 72 tasks")
    return BenchmarkSpec(
        name=f"eight-ball-v19-pilot20-{profile}-fixed-prompt",
        description=(
            f"Full-control v19 Qwen one-shot GSPO pilot under the exact {profile} "
            "playable observation. One unrestricted JSON shot is physically "
            "replayed by guarded Game.play. Invalid/foul shots score zero; "
            "clean shots score 0.45 guarded search24 eventual win plus 0.45 "
            "separately implemented physics search8 eventual win plus 0.10 physical "
            "tactical quality. 474 distinct train states cover all "
            "15 reachable v6 strata and 24 rare defense/position states. "
            "Only screened hard/rare states with same-prompt clean reward "
            "variation are repeated sixfold under a disclosed post-v18-screen "
            "revision. 72 disjoint development states "
            "are held out. Sealed skill evaluation uses separate fresh racks."),
        runtime=DockerfileBuild("Dockerfile"), tasks=tasks,
    )
