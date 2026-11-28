"""Immutable state tasks; Trajectory samples each exact prompt eight times."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v18_signal.manifest import (SAMPLES_PER_PROMPT, manifest,
                                                    rows_for)
from diverse_collection_v18_signal.protocol import PROFILES


def task_name(mode: str, profile: str, row: dict) -> str:
    return (f"v18-{mode}-{profile}-{row['split']}-{row['source']}-"
            f"{row['source_task_id']:06d}")


def task_spec(mode: str, profile: str, row: dict) -> TaskSpec:
    if profile not in PROFILES:
        raise ValueError("Unknown v18 exact-live protocol")
    return TaskSpec(
        name=task_name(mode, profile, row), split=row["split"],
        run_command=("python -u -m diverse_collection_v18_signal.harness "
                     f"--mode {mode} --profile {profile} --split {row['split']} "
                     f"--source {row['source']} "
                     f"--task-id {row['source_task_id']}"),
        tags=["8-ball", "v3-full-control", "one-actor-shot", "exact-live-prompt",
              "guarded-playable-physics", "v5-terminal-tactical-reward",
              f"profile-{profile}", f"scenario-{row['scenario']}",
              f"bucket-{row['bucket']}",
              f"source-id-{row['source_task_id']}",
              f"public-state-{row['state_sha256'][:24]}"],
    )


def build_spec(mode: str, profile: str) -> BenchmarkSpec:
    if profile not in PROFILES:
        raise ValueError("V17 must choose a supported live protocol")
    rows = rows_for(mode)
    tasks = [task_spec(mode, profile, row) for row in rows]
    if len({task.name for task in tasks}) != len(rows):
        raise ValueError("Duplicate v18 task identity")
    return BenchmarkSpec(
        name=f"eight-ball-v18-{mode}-{profile}-fixed-prompt-v2",
        description=(
            f"Exact browser-compatible {profile} one-shot prompt, unrestricted v3 controls, "
            "guarded Game.play physics, and v5 terminal/tactical grade. Each "
            f"of {len(rows)} public states is sampled {SAMPLES_PER_PROMPT} times "
            "under the identical task. No presentation seed or witness enters "
            "the prompt. This screen alone never authorizes training."
        ),
        runtime=DockerfileBuild("Dockerfile"), tasks=tasks,
    )


def evaluation_options(mode: str) -> dict:
    rows = rows_for(mode)
    return {
        "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
        "max_output_tokens_per_turn": 4096,
        "max_output_tokens_per_trajectory": 8192,
        "max_turns_per_trajectory": 2,
        "trajectory_timeout_seconds": 3600,
        "val_num_tasks": len(rows),
        "val_trajectories_per_task": SAMPLES_PER_PROMPT,
        "val_max_concurrent_trajectories": 64,
    }


def evaluation_selection(mode: str) -> dict:
    """Pass this alongside options; Trajectory defaults to test otherwise."""
    rows = rows_for(mode)
    return {"task_split": "all", "expected_task_count": len(rows),
            "expected_native_rollouts": len(rows) * SAMPLES_PER_PROMPT,
            "required_repeats_per_task": SAMPLES_PER_PROMPT}


def require_submission_ready(mode: str, profile: str) -> None:
    """Fail closed for future paid runners until mining and v17 are sealed."""
    chosen = manifest()
    if chosen["v17_live_protocol_pending"] or \
            chosen.get("selected_training_profile") != profile:
        raise ValueError("V17 training parent has not been frozen to this profile")
    if chosen.get("experimental_parent") and \
            (chosen.get("v17_promotion_passed") is not False or
             chosen.get("experimental_parent_gate", {}).get("passed") is not True):
        raise ValueError("Experimental training parent lacks its strict v17 exception gate")
    if mode == "full1608" and chosen["nominations_pending_mining"]:
        raise ValueError("Decisive hard nominations are still provisional")
    selection = evaluation_selection(mode)
    if selection["task_split"] != "all" or \
            selection["expected_native_rollouts"] != len(rows_for(mode)) * 8:
        raise ValueError("Paid v18 evaluation must sample every task eight times")
