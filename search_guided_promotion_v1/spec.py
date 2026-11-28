"""Two sealed, test-only specs: 40 development and 1,600 confirmation games."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v11.constants import SECRET_NAME
from search_guided_promotion_v1.harness import VERSION
from search_guided_promotion_v1.openings import game_identities, verify_openings


SPEC_NAMES = {
    "dev": "eight-ball-search-guided-promotion-dev-v1",
    "confirm": "eight-ball-search-guided-promotion-sealed-v1",
}
GAME_COUNTS = {stage: len(game_identities(stage)) for stage in SPEC_NAMES}
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 8,
}


def task_spec(stage: str, kind: str, seed: int, opponent: str,
              seat: int) -> TaskSpec:
    if (stage not in SPEC_NAMES or
            (kind, seed, opponent, seat) not in game_identities(stage)):
        raise ValueError("Game identity is outside the frozen gate")
    return TaskSpec(
        name=f"sgp-v1-{stage}-{kind}-{seed}-vs-{opponent}-seat-{seat}",
        split="test",
        run_command=(f"python -u -m search_guided_promotion_v1.harness "
                     f"--stage {stage} --kind {kind} --seed {seed} "
                     f"--opponent {opponent} --actor-seat {seat}"),
        env_vars=({SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)}
                  if opponent == "step49" else {}),
        tags=["8-ball", VERSION, "full-v3-controls", "league-v4-observation",
              "guarded-pooltool", f"stage-{stage}", f"opponent-{opponent}"],
    )


def build_spec(stage: str) -> BenchmarkSpec:
    verify_openings()
    if stage not in SPEC_NAMES:
        raise ValueError("Unknown promotion gate stage")
    return BenchmarkSpec(
        name=SPEC_NAMES[stage],
        description=(
            f"{stage} full-game promotion gate. Qwen candidate or step49 controls "
            "both actor seats on identical fresh post-break and varied-break "
            "openings, against the exact frozen step49 deployment and private "
            "guarded search24. Native winner reward, unmodified league-v4 "
            "observation, and unrestricted v3 shot JSON. No training tasks."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, kind, seed, opponent, seat)
               for kind, seed, opponent, seat in game_identities(stage)],
    )
