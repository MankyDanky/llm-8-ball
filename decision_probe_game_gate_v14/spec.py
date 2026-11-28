"""Immutable dev and confirmation task manifests for both Qwen checkpoints."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_probe_game_gate_v14.openings import identities, verify_openings
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v12.probe import PROTOCOL_ID


SPEC_NAMES = {
    "dev": "eight-ball-two-probe-full-game-dev-v14",
    "confirm": "eight-ball-two-probe-full-game-confirm-v14",
}
GAME_COUNTS = {stage: len(identities(stage)) * 2 for stage in SPEC_NAMES}
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 1.0,
    "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 262144,
    "max_turns_per_trajectory": 240,
    "trajectory_timeout_seconds": 10800,
    "val_max_concurrent_trajectories": 4,
}


def task_spec(stage: str, kind: str, seed: int, seat: int,
              *, with_runtime: bool = False) -> TaskSpec:
    if stage not in SPEC_NAMES or (kind, seed) not in identities(stage) or \
            type(seat) is not int or seat not in (0, 1):
        raise ValueError("Game identity is outside frozen stage manifest")
    values = dict(
        name=f"probe-game-v14-{stage}-{kind}-seed-{seed}-actor-seat-{seat}",
        split="test",
        run_command=("python -u -m decision_probe_game_gate_v14.harness "
                     f"--kind {kind} --seed {seed} --actor-seat {seat} "
                     f"--deployment-id {STEP49_DEPLOYMENT_ID}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "two-probe-every-actor-turn", "one-shot-step49-opponent",
              "full-v3-controls", "guarded-physics-v8", stage],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec(stage: str) -> BenchmarkSpec:
    if stage not in SPEC_NAMES:
        raise ValueError("Unknown promotion stage")
    verify_openings()
    tasks = [task_spec(stage, kind, seed, seat)
             for kind, seed in identities(stage) for seat in (0, 1)]
    if len(tasks) != GAME_COUNTS[stage] or \
            len({task.name for task in tasks}) != len(tasks):
        raise RuntimeError("Promotion manifest lost a game identity")
    return BenchmarkSpec(
        name=SPEC_NAMES[stage],
        description=(f"{PROTOCOL_ID}: actor Qwen uses two guarded, non-mutating "
                     "full-v3 probes before every final shot. The frozen one-shot "
                     "step49 deployment takes the opposing seat. The same task "
                     "manifest and inference options are evaluated separately "
                     "on step49 and the five-step candidate checkpoint, both "
                     "seats of every fresh post-break and varied-break rack. "
                     "Native guarded Game.play determines full-game outcomes."),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )
