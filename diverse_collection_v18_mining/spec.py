"""One immutable train task per table; evaluation samples each prompt twice."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v18_mining.protocol import PROFILES
from diverse_collection_v18_mining.selection import manifest


def task_spec(ref: dict, profile: str) -> TaskSpec:
    if profile not in PROFILES:
        raise ValueError("Unknown exact-live profile")
    source_id = ref["source_task_id"]
    return TaskSpec(
        name=f"v18mine-train-v6-{source_id:06d}",
        split="train",
        run_command=("python -u -m diverse_collection_v18_mining.harness "
                     f"--task-id {source_id} --profile {profile}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", "train-only-mining", profile,
              f"scenario-{ref['scenario']}", f"source-id-{source_id}",
              f"source-state-sha256-{ref['state_sha256'][:32]}"],
    )


def build_spec(profile: str) -> BenchmarkSpec:
    if profile not in PROFILES:
        raise ValueError("Unknown exact-live profile")
    tasks = [task_spec(ref, profile) for ref in manifest()["tables"]]
    if len(tasks) != 120 or len({task.name for task in tasks}) != 120:
        raise ValueError("Mining spec must contain 120 unique train tasks")
    return BenchmarkSpec(
        name=f"eight-ball-v18-train-mining-{profile}",
        description=(
            "Train-split-only exploratory mining of 120 public v6 reachable "
            "pool tables, eight geometry-diverse tables per stratum, each "
            "sampled twice from the identical exact-live prompt at temperature "
            "one. A shot can choose any valid angle, power, side/top spin, "
            "elevation, cue placement, call, or safety. Guarded Game.play "
            "executes the first shot; the fixed search24 continuation and "
            "physical successor yield the existing 90/10 hybrid reward. "
            "This exploratory screen cannot establish GSPO signal or authorize "
            "long training. No held-out tables or private witness actions are "
            "used to nominate training tables."
        ),
        runtime=DockerfileBuild("Dockerfile"), tasks=tasks)
