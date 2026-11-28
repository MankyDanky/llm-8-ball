"""One test-only benchmark pairs v4 and v12 prompts on identical full games."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from prompt_gate_v12.harness import DEPLOYMENT_ID, SECRET_NAME
from prompt_gate_v12.openings import game_identities, verify_openings


SPEC_NAME = "eight-ball-open-table-hint-coverage-v12-ab"
GAME_COUNT = len(game_identities())
OPTIONS = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 8,
}


def task_spec(kind: str, seed: int, seat: int, variant: str) -> TaskSpec:
    if (kind, seed, seat, variant) not in game_identities():
        raise ValueError("Task is outside the paired prompt gate")
    return TaskSpec(
        name=f"prompt-v12-{kind}-{seed}-seat-{seat}-{variant}",
        split="test",
        run_command=(f"python -u -m prompt_gate_v12.harness "
                     f"--kind {kind} --seed {seed} --actor-seat {seat} "
                     f"--variant {variant}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "prompt-gate-v12", "full-v3-controls",
              "guarded-physics", "same-checkpoint", f"prompt-{variant}"],
    )


def build_spec() -> BenchmarkSpec:
    verify_openings()
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Test-only paired Qwen step49 full-game prompt A/B on 25 fresh "
            "post-break plus 25 fresh varied-break racks in both seats. "
            "Both actor arms use the same checkpoint, v3 shot controls, "
            "guarded playable physics, strict rules, and frozen step49 "
            "opponent with unchanged v4 observation. The sole actor change "
            "is one advisory row per legal open-table ball."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(kind, seed, seat, variant)
               for kind, seed, seat, variant in game_identities()],
    )
