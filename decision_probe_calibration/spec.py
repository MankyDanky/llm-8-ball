"""A separate managed evaluation manifest for exact 15-state × 8-repeat probes."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import load_pilot_state
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v12.probe import PROTOCOL_ID


SPEC_NAME_BASE = "eight-ball-two-probe-managed-calibration-v2"
STATES = 15
REPEAT_OPTIONS = (2, 8)


def spec_name(repeats: int) -> str:
    if repeats not in REPEAT_OPTIONS:
        raise ValueError("Managed probe repeats must be 2 or 8")
    return f"{SPEC_NAME_BASE}-r{repeats}"


def task_spec(state_id: int, repeat_id: int, split: str,
              *, repeats: int = 8) -> TaskSpec:
    spec_name(repeats)
    if (split not in {"train", "test"} or type(state_id) is not int or
            type(repeat_id) is not int or not 0 <= state_id < STATES or
            not 0 <= repeat_id < (repeats if split == "test" else 1)):
        raise ValueError("Probe calibration task identity is invalid")
    # Test task names and commands both encode the complete unique pair.
    return TaskSpec(
        name=f"probe-v2-{split}-s{state_id:02d}-r{repeat_id:02d}",
        split=split,
        run_command=(
            "python -u -m decision_probe_calibration.harness "
            f"--state-id {state_id} --repeat-id {repeat_id} --split {split} "
            f"--deployment-id {STEP49_DEPLOYMENT_ID}"
        ),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "probe-calibration", "two-nonmutating-probes",
              "one-full-control-final-shot", "frozen-step49-both-seats",
              "guarded-pooltool"],
    )


def build_spec(*, repeats: int = 8) -> BenchmarkSpec:
    name = spec_name(repeats)
    scenarios = [load_pilot_state(i, "test")["scenario"]
                 for i in range(STATES)]
    if len(set(scenarios)) != STATES:
        raise RuntimeError("First 15 test states are not one per scenario")
    return BenchmarkSpec(
        name=name,
        description=(
            f"Protocol {PROTOCOL_ID}. Evaluation-only calibration of two guarded, non-mutating v3 "
            "shot probes followed by one unrestricted final shot on the "
            "same pinned state. Immediate physics feedback contains no "
            "continuation result. The pinned step-49 deployment plays both "
            "seats after final and, for comparison only, first probe. Native "
            "reward is final v11 game score. Exactly 15 development states "
            f"times {repeats} explicit repeat tasks; no task-level oversampling."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        # Trajectory expects both splits in a benchmark. The train split is a
        # small manifest placeholder; this spec must never start a train run.
        tasks=[task_spec(i, 0, "train", repeats=repeats)
               for i in range(STATES)] +
              [task_spec(i, r, "test", repeats=repeats)
               for i in range(STATES) for r in range(repeats)],
    )
