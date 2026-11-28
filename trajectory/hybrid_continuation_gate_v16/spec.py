"""Two local-only Trajectory manifests for development and sealed confirmation."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from hybrid_continuation_gate_v16.harness import (
    MAX_SHOTS, MAX_TOKENS, SECRET_NAME, TEMPERATURE, TOP_P,
)
from hybrid_continuation_gate_v16.openings import (
    game_identities, load_opening, verify_openings,
)


SPEC_NAME = {
    "dev": "eight-ball-v16-continuation-direct-match-development",
    "confirm": "eight-ball-v16-continuation-direct-match-confirmation",
}
OPTIONS = {
    "reasoning_effort": "off",
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "max_output_tokens_per_turn": MAX_TOKENS,
    "max_output_tokens_per_trajectory": MAX_TOKENS * MAX_SHOTS,
    "max_turns_per_trajectory": MAX_SHOTS + 20,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 8,
}


def task_spec(stage: str, kind: str, seed: int, seat: int) -> TaskSpec:
    if (stage not in SPEC_NAME or type(seat) is not int or seat not in (0, 1) or
            (kind, seed, seat) not in game_identities(stage)):
        raise ValueError("Task outside the frozen checkpoint gate")
    load_opening(stage, kind, seed)
    return TaskSpec(
        name=f"hybrid-v16-{stage}-{kind}-{seed}-seat-{seat}",
        split="test",
        run_command=(f"python -u -m hybrid_continuation_gate_v16.harness "
                     f"--stage {stage} --kind {kind} --seed {seed} "
                     f"--actor-seat {seat}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "same-prompt-v14", "full-control-v3",
              "guarded-pooltool", "direct-checkpoint-match", stage],
    )


def build_spec(stage: str) -> BenchmarkSpec:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown checkpoint gate stage")
    verify_openings(stage)
    return BenchmarkSpec(
        name=SPEC_NAME[stage],
        description=(
            f"{stage} direct full-game checkpoint match against exact playable "
            "Qwen step49. Both seats get the identical prompt-v14 observation "
            "function, system prompt, unrestricted v3 shot controls, temperature "
            "zero, top-p one, thinking off, and 1024 output tokens per shot. "
            "Guarded Pooltool physics and the playable 8-ball rules determine "
            "the native game win/draw/loss. Fresh post-break and varied-break "
            "racks are played in both seats; the precommitted confirmation "
            "racks are sealed from development."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, kind, seed, seat)
               for kind, seed, seat in game_identities(stage)],
    )
