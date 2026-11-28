"""Optional pinned Trajectory specs for Claude/GPT versus selected v19 Qwen."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from v19_external_ai_gate.harness import (
    CHECKPOINT_ENV, DEPLOYMENT_ENV, MAX_SHOTS, MAX_TOKENS,
    SECRET_NAME, TEMPERATURE, TOP_P,
)
from v19_external_ai_gate.openings import game_identities, load_opening, verify_openings


MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
SPEC_NAME = {stage: f"eight-ball-v19-external-varied-break-{stage}"
             for stage in ("dev", "confirm")}
OPTIONS = {
    "reasoning_effort": "minimal", "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "max_output_tokens_per_turn": MAX_TOKENS,
    "max_output_tokens_per_trajectory": MAX_TOKENS * MAX_SHOTS,
    "max_turns_per_trajectory": MAX_SHOTS + 20,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 4,
}


def task_spec(stage: str, seed: int, seat: int,
              deployment_id: str, checkpoint_id: str) -> TaskSpec:
    if (stage not in SPEC_NAME or (seed, seat) not in game_identities(stage) or
            not deployment_id.startswith("dpy_") or
            not checkpoint_id.startswith("cpt_")):
        raise ValueError("External match task is outside frozen cohort")
    load_opening(stage, seed)
    return TaskSpec(
        name=f"external-v19-{stage}-{seed}-seat-{seat}", split="test",
        run_command=(f"python -u -m v19_external_ai_gate.harness "
                     f"--stage {stage} --seed {seed} --actor-seat {seat}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  DEPLOYMENT_ENV: deployment_id,
                  CHECKPOINT_ENV: checkpoint_id},
        tags=["8-ball", "v19", "same-prompt-v14", "full-control-v3",
              "guarded-pooltool", "fresh-varied-break", "direct-external", stage],
    )


def build_spec(stage: str, deployment_id: str,
               checkpoint_id: str) -> BenchmarkSpec:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown external stage")
    verify_openings(stage)
    return BenchmarkSpec(
        name=f"{SPEC_NAME[stage]}-{checkpoint_id[-8:]}",
        description=(
            f"Optional {stage} direct complete-game match: managed Claude Sonnet "
            "5.5 or GPT-6.1 Sol versus selected experimental v19 Qwen. Both "
            "receive identical prompt-v14 observations and unrestricted v3 "
            "shot controls. Pinned Qwen test deployment and exact guarded "
            "Pooltool game rules. Fresh varied-break racks, both seats. "
            "Model-specific run options and native results are audited before "
            "any comparison claim."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, seed, seat, deployment_id, checkpoint_id)
               for seed, seat in game_identities(stage)],
    )
