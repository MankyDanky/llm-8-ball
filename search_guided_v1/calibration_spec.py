"""Exactly 15 source test states times eight independent native tasks."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import load_pilot_state
from search_guided_v1.harness import VERSION


SPEC_NAME = "eight-ball-private-search24-full-game-calibration-v1-r8"
STATES = 15
REPEATS = 8
TASK_COUNT = STATES * REPEATS


def task_spec(state_id: int, repeat_id: int, split: str,
              *, with_runtime: bool = False) -> TaskSpec:
    if (split not in ("train", "test") or type(state_id) is not int or
            type(repeat_id) is not int or not 0 <= state_id < STATES or
            not 0 <= repeat_id < (REPEATS if split == "test" else 1)):
        raise ValueError("Calibration task identity is invalid")
    options = dict(
        name=f"private-search-cal-{split}-s{state_id:02d}-r{repeat_id:02d}",
        split=split,
        run_command=("python -u -m search_guided_v1.calibration_harness "
                     f"--state-id {state_id} --repeat-id {repeat_id} --split {split}"),
        tags=["8-ball", VERSION, "calibration-r8", "private-search24",
              "full-v3-controls", "league-v4-observation", "guarded-pooltool"],
    )
    if with_runtime:
        options["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**options)


def build_spec() -> BenchmarkSpec:
    scenarios = [load_pilot_state(i, "test")["scenario"] for i in range(STATES)]
    if len(set(scenarios)) != STATES:
        raise RuntimeError("First 15 test states are not one per scenario")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=("Evaluation-only search24 full-game reward variation screen. "
                     "Fifteen distinct exploratory test states, each with eight "
                     "explicit uniquely named repeat tasks. Qwen step49 controls "
                     "one seat with unchanged playable league-v4 observation and "
                     "unrestricted v3 shots; private search24 plays the other seat. "
                     "One native winner grade per full guarded game. Train split "
                     "is a 15-task placeholder and must never be used for RL."),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, 0, "train") for i in range(STATES)] +
              [task_spec(i, r, "test") for i in range(STATES)
               for r in range(REPEATS)],
    )
