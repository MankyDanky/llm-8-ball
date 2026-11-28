"""Two local-only Trajectory manifests for development and sealed confirmation."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from hybrid_live_protocol_gate_v17.harness import (
    MAX_SHOTS, MAX_TOKENS, SECRET_NAME, TEMPERATURE, TOP_P,
)
from hybrid_live_protocol_gate_v17.openings import (
    game_identities, load_opening, verify_openings,
)


SPEC_NAME = {
    "dev": "eight-ball-v17-live-protocol-pilot-development",
    "confirm": "eight-ball-v17-live-protocol-pilot-confirmation",
}
OPTIONS = {
    "reasoning_effort": "off",
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "max_output_tokens_per_turn": MAX_TOKENS,
    "max_output_tokens_per_trajectory": 65536,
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
        name=f"live-v17-{stage}-{kind}-{seed}-seat-{seat}",
        split="test",
        run_command=(f"python -u -m hybrid_live_protocol_gate_v17.harness "
                     f"--stage {stage} --kind {kind} --seed {seed} "
                     f"--actor-seat {seat}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "candidate-v14", "fixed-live-v4", "full-control-v3",
              "guarded-pooltool", "direct-checkpoint-match", stage],
    )


def build_spec(stage: str) -> BenchmarkSpec:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown checkpoint gate stage")
    verify_openings(stage)
    return BenchmarkSpec(
        name=SPEC_NAME[stage],
        description=(
            f"{stage} full-game pilot step10 versus exact live step49 policy. "
            "The candidate receives prompt-v14 advice; fixed step49 receives "
            "the browser's league-v4 observation. Both use the same system "
            "prompt, unrestricted v3 shot controls, temperature zero, top-p "
            "one, thinking off, and 4096 output tokens per shot. "
            "Guarded Pooltool physics and the playable 8-ball rules determine "
            "the native game win/draw/loss. Fresh post-break and varied-break "
            "racks are played in both seats; the precommitted confirmation "
            "racks are sealed from development."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, kind, seed, seat)
               for kind, seed, seat in game_identities(stage)],
    )
