"""Optional direct v19-versus-training-parent match on the same fresh racks."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from v19_full_game_eval.harness import PARENT_DEPLOYMENT_ENV, SECRET_NAME
from v19_full_game_eval.openings import game_identities, load_opening, verify_openings


SPEC_NAME = {
    "dev": "eight-ball-v19-versus-parent-development",
    "confirm": "eight-ball-v19-versus-parent-confirmation",
}


def identities(stage: str) -> list[tuple[str, int, int]]:
    return game_identities(stage)


def task_spec(stage: str, kind: str, seed: int, seat: int,
              parent_deployment_id: str) -> TaskSpec:
    if (stage not in SPEC_NAME or not parent_deployment_id.startswith("dpy_") or
            (kind, seed, seat) not in identities(stage)):
        raise ValueError("Parent task outside frozen cohort or no deployment")
    load_opening(stage, kind, seed)
    return TaskSpec(
        name=f"v19-{stage}-parent-{kind}-{seed}-seat-{seat}",
        split="test",
        run_command=(f"python -u -m v19_full_game_eval.harness "
                     f"--stage {stage} --kind {kind} --seed {seed} "
                     f"--actor-seat {seat} --opponent parent"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  PARENT_DEPLOYMENT_ENV: parent_deployment_id},
        tags=["8-ball", "v19", "parent-v14", "full-control-v3",
              "guarded-pooltool", "fresh-paired-game", stage],
    )


def build_spec(stage: str, parent_deployment_id: str) -> BenchmarkSpec:
    if stage not in SPEC_NAME:
        raise ValueError("Unknown parent comparison stage")
    verify_openings(stage)
    return BenchmarkSpec(
        name=SPEC_NAME[stage],
        description=(
            "Direct experimental v19 versus its pilot-v14 training parent on "
            f"fresh {stage} paired complete games. Both receive prompt-v14, "
            "unrestricted v3 shot controls, zero-temperature inference, and "
            "4096 output tokens. Exact guarded playable physics and rules. "
            "Parent deployment is bound to the pinned pilot checkpoint."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(stage, kind, seed, seat, parent_deployment_id)
               for kind, seed, seat in identities(stage)],
    )
