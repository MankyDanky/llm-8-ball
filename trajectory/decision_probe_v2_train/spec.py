"""The frozen 750-train/75-development two-probe curriculum manifest."""

from __future__ import annotations

from trajectory import BenchmarkSpec, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild

from decision_v10.dataset import pilot_count
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v12.probe import PROTOCOL_ID


TRAIN_SPEC_NAME = "eight-ball-step49-two-probe-pilot-v1"
EVAL_SPEC_NAME = "eight-ball-step49-two-probe-heldout-v1"
TRAIN_COUNT = 750
DEV_COUNT = 75
EXPLORATORY_COUNT = 15
INDEPENDENT_COUNT = DEV_COUNT - EXPLORATORY_COUNT


def task_spec(task_id: int, split: str, *, with_runtime: bool = False) -> TaskSpec:
    if split not in ("train", "test") or type(task_id) is not int or \
            not 0 <= task_id < pilot_count(split):
        raise ValueError("Task is outside the frozen decision-v10 selection")
    values = dict(
        name=f"probe-train-v1-{split}-{task_id:06d}", split=split,
        run_command=("python -u -m decision_probe_v2_train.harness "
                     f"--task-id {task_id} --split {split} "
                     f"--deployment-id {STEP49_DEPLOYMENT_ID}"),
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "two-nonmutating-probes", "one-unrestricted-v3-final",
              "one-frozen-step49-game", "guarded-pooltool",
              "decision-v10-pilot-selection"],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def build_spec(*, purpose: str = "train") -> BenchmarkSpec:
    if pilot_count("train") != TRAIN_COUNT or pilot_count("test") != DEV_COUNT:
        raise RuntimeError("Frozen decision source count changed")
    if purpose not in ("train", "eval"):
        raise ValueError("Purpose must be train or eval")
    training = purpose == "train"
    return BenchmarkSpec(
        name=TRAIN_SPEC_NAME if training else EVAL_SPEC_NAME,
        description=(f"Protocol {PROTOCOL_ID}: exactly two non-mutating guarded "
                     "physics probes, followed by one unrestricted full-v3 final "
                     "shot from the original state. Only that final shot receives "
                     "one completed-game v11 reward after frozen step49 plays both "
                     "seats. No first-probe counterfactual full game is graded. "
                     "Train/test use the immutable decision-v10 selection. " +
                     ("Pilot validation contains only exploratory test IDs 0-14; "
                      "IDs 15-74 are absent from this spec."
                      if training else
                      "Evaluation contains all 75 test IDs, but only IDs 15-74 "
                      "count toward independent checkpoint evidence.")),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(index, split)
               for split, count in (("train", TRAIN_COUNT),
                                    ("test", EXPLORATORY_COUNT if training else DEV_COUNT))
               for index in range(count)],
    )
