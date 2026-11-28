"""Fifteen disjoint train-source states, each repeated as eight eval tasks."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from search_guided_hard_v1.dataset import STATES, verify_selection
from search_guided_v1.harness import VERSION


SPEC_NAME = "eight-ball-private-search24-hard-state-calibration-v1-r8"
REPEATS = 8
TASK_COUNT = STATES * REPEATS


def task_spec(state_id: int, repeat_id: int, split: str,
              *, with_runtime: bool = False) -> TaskSpec:
    if (split not in ("train", "test") or type(state_id) is not int or
            type(repeat_id) is not int or not 0 <= state_id < STATES or
            not 0 <= repeat_id < (REPEATS if split == "test" else 1)):
        raise ValueError("Hard-state calibration task identity is invalid")
    options = dict(
        name=f"private-search-hard-{split}-s{state_id:02d}-r{repeat_id:02d}",
        split=split,
        run_command=("python -u -m search_guided_hard_v1.harness "
                     f"--state-id {state_id} --repeat-id {repeat_id} --split {split}"),
        tags=["8-ball", VERSION, "hard-state-calibration-r8",
              "private-search24", "full-v3-controls", "league-v4-observation",
              "guarded-pooltool", "v10-train-source"],
    )
    if with_runtime:
        options["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**options)


def build_spec() -> BenchmarkSpec:
    if len(verify_selection()) != STATES:
        raise ValueError("Frozen hard-state selection is incomplete")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=("Exploratory evaluation-only private-search24 full-game "
                     "reward-variation screen on fifteen new hash-disjoint "
                     "decision-v10 train-source states. Eight uniquely named "
                     "temperature-1.0 eval tasks per state. Qwen step49 uses "
                     "the exact playable league-v4 prompt, unrestricted v3 "
                     "shots, and guarded pool physics. The source split is "
                     "train, but the 120 managed calibration tasks use the "
                     "test label; the 15 train tasks are placeholders and "
                     "must not be used for RL."),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(i, 0, "train") for i in range(STATES)] +
              [task_spec(i, r, "test") for i in range(STATES)
               for r in range(REPEATS)],
    )
