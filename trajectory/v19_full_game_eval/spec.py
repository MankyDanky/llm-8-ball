"""Sealed Trajectory benchmark specs for fresh complete pool games."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from v19_full_game_eval.harness import (
    MAX_SHOTS, MAX_TOKENS, SECRET_NAME, TEMPERATURE, TOP_P,
)
from v19_full_game_eval.openings import game_identities, load_opening, verify_openings


SPEC_NAME = {
    "dev": "eight-ball-v19-fresh-full-game-development",
    "confirm": "eight-ball-v19-fresh-full-game-confirmation",
}
OPPONENTS_BY_STAGE = {"dev": ("step49",),
                      "confirm": ("step49", "search8")}
OPTIONS = {
    "reasoning_effort": "off", "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "max_output_tokens_per_turn": MAX_TOKENS,
    "max_output_tokens_per_trajectory": 65536,
    "max_turns_per_trajectory": MAX_SHOTS + 20,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 8,
}


def evaluation_options(stage: str) -> dict:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown evaluation stage")
    options = dict(OPTIONS)
    if stage == "confirm":
        options["val_max_concurrent_trajectories"] = 32
    return options


def task_spec(stage: str, kind: str, seed: int, seat: int,
              opponent: str) -> TaskSpec:
    if (stage not in SPEC_NAME or opponent not in OPPONENTS_BY_STAGE[stage] or
            type(seat) is not int or seat not in (0, 1) or
            (kind, seed, seat) not in game_identities(stage)):
        raise ValueError("Task outside the frozen full-game cohort")
    load_opening(stage, kind, seed)
    return TaskSpec(
        name=f"v19-{stage}-{opponent}-{kind}-{seed}-seat-{seat}",
        split="test",
        run_command=(f"python -u -m v19_full_game_eval.harness "
                     f"--stage {stage} --kind {kind} --seed {seed} "
                     f"--actor-seat {seat} --opponent {opponent}"),
        env_vars=({SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)}
                  if opponent == "step49" else {}),
        tags=["8-ball", "v19", "full-control-v3", "guarded-pooltool",
              "fresh-paired-game", opponent, stage],
    )


def identities(stage: str) -> list[tuple[str, int, int, str]]:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown evaluation stage")
    return [(kind, seed, seat, opponent)
            for opponent in OPPONENTS_BY_STAGE[stage]
            for kind, seed, seat in game_identities(stage)]


def build_spec(stage: str) -> BenchmarkSpec:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown evaluation stage")
    verify_openings(stage)
    return BenchmarkSpec(
        name=SPEC_NAME[stage],
        description=(
            f"Fresh {stage} full-game v19 checkpoint evaluation. Exact playable "
            "unrestricted v3 shot parser and guarded Pooltool physics. "
            "Candidate receives prompt-v14; playable step49 receives its "
            "league-v4 prompt. Search8 is a deterministic local physics "
            "opponent. Both seats on precommitted varied-break and post-break "
            "racks. Native game result only. Confirmation racks are sealed "
            "until development passes."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, *row) for row in identities(stage)],
    )
