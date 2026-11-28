"""Pinned same-observation Trajectory specs for candidate and step49 arms."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from hybrid_external_match_v15.harness import (
    CHECKPOINT_ENV, DEPLOYMENT_ENV, MAX_SHOTS, MAX_TOKENS, SECRET_NAME,
    TEMPERATURE, TOP_P,
)
from hybrid_external_match_v15.openings import identities, load_opening


MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
SPEC_PREFIX = "eight-ball-v15-v14-prompt-external-match"
OPTIONS = {
    "reasoning_effort": "minimal", "temperature": TEMPERATURE,
    "top_p": TOP_P, "max_output_tokens_per_turn": MAX_TOKENS,
    "max_output_tokens_per_trajectory": MAX_TOKENS * MAX_SHOTS,
    "max_turns_per_trajectory": MAX_SHOTS + 20,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 4,
}


def task_spec(arm: str, kind: str, seed: int, seat: int,
              deployment_id: str, checkpoint_id: str,
              *, with_runtime: bool = False) -> TaskSpec:
    if (arm not in {"step49", "candidate"} or
            (kind, seed, seat) not in identities() or
            not deployment_id or not checkpoint_id):
        raise ValueError("External match task is outside the frozen comparison")
    load_opening(kind, seed)
    kwargs = dict(
        name=f"external-v15-{kind}-{seed}-seat-{seat}", split="test",
        run_command=(f"python -u -m hybrid_external_match_v15.harness "
                     f"--kind {kind} --seed {seed} --actor-seat {seat}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  DEPLOYMENT_ENV: deployment_id,
                  CHECKPOINT_ENV: checkpoint_id},
        tags=["8-ball", "same-prompt-v14", "full-control-v3",
              "guarded-pooltool", "paired-direct-external-match", arm],
    )
    if with_runtime:
        kwargs["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**kwargs)


def build_spec(arm: str, deployment_id: str,
               checkpoint_id: str) -> BenchmarkSpec:
    if arm not in {"step49", "candidate"}:
        raise ValueError("Unknown comparison arm")
    return BenchmarkSpec(
        name=f"{SPEC_PREFIX}-{arm}-{checkpoint_id[-8:]}",
        description=(
            "Independent 24-game direct comparison on six fresh post-break "
            "and six fresh varied-break physical tables, each in both seats. "
            "A managed GPT or Claude policy and the pinned Qwen checkpoint "
            "receive the exact same prompt-v14 observation, system prompt, "
            "unrestricted v3 shot controls, temperature zero, and 1024 "
            "output tokens per shot. Guarded Pooltool and playable 8-ball "
            "rules determine the native game result. A separate spec for "
            "each Qwen arm uses identical cases, prompt, and runtime."),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(arm, kind, seed, seat, deployment_id, checkpoint_id)
               for kind, seed, seat in identities()],
    )
