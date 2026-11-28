"""Trajectory manifest for broad, physically reachable full-game shot RL."""

from __future__ import annotations

from trajectory import BenchmarkSpec, TaskSpec
from trajectory.lib import DockerfileBuild

from diverse_collection_v5.selection import (RARE_SCENARIOS, TRAIN_PER_SCENARIO,
                                             V6_SCENARIOS, source_references)


SPEC_NAME = "eight-ball-broad-fullgame-hybrid-v5"


def _selected(split: str, *, per_scenario: int | None,
              rare_repeats: int):
    counts = {scenario: 0 for scenario in V6_SCENARIOS}
    for ref in source_references(split):
        if ref["source"] == "v6":
            scenario = ref["scenario"]
            if per_scenario is not None and counts[scenario] >= per_scenario:
                continue
            counts[scenario] += 1
            yield ref, 0
        elif ref["scenario"] in RARE_SCENARIOS:
            for repeat_index in range(rare_repeats):
                yield ref, repeat_index
        else:
            yield ref, 0
    if per_scenario is not None and any(n != per_scenario for n in counts.values()):
        raise ValueError(f"The {split} selection lacks a full scenario prefix")


def task_spec(ref: dict, split: str, repeat_index: int) -> TaskSpec:
    if split not in {"train", "test"} or repeat_index < 0:
        raise ValueError("Invalid v5 task identity")
    source, source_id = ref["source"], ref["source_task_id"]
    return TaskSpec(
        name=f"v5-{split}-{source}-{source_id:06d}-repeat-{repeat_index:02d}",
        split=split,
        run_command=(f"python -u -m diverse_collection_v5.harness "
                     f"--source {source} --task-id {source_id} --split {split} "
                     f"--repeat-index {repeat_index}"),
        tags=["8-ball", "full-control-v3", "guarded-pooltool",
              "one-actor-shot", "fixed-full-game-continuation", "prompt-v14",
              f"source-{source}", f"source-id-{source_id}",
              f"scenario-{ref['scenario']}",
              f"source-state-sha256-{ref['state_sha256'][:32]}"],
    )


def build_spec(*, train_per_scenario: int = TRAIN_PER_SCENARIO,
               test_per_scenario: int | None = 20,
               rare_train_repeats: int = 8) -> BenchmarkSpec:
    """Keep every selected source identity and exact train/test provenance.

    The default includes 6,000 distinct v6 train tables, 36 unique v1 rare
    states, and seven additional samples of each of 24 v1 safety/position
    states. Held-out defaults to 20 per v6 stratum plus all 12 v1 test rows.
    Set test_per_scenario=None to use all 1,212 unique held-out tables.
    """
    if type(train_per_scenario) is not int or not 1 <= train_per_scenario <= TRAIN_PER_SCENARIO:
        raise ValueError("train_per_scenario must be in 1..400")
    if test_per_scenario is not None and (type(test_per_scenario) is not int or
                                          not 1 <= test_per_scenario <= 40):
        raise ValueError("test_per_scenario must be in 1..40 or None")
    if type(rare_train_repeats) is not int or not 1 <= rare_train_repeats <= 16:
        raise ValueError("rare_train_repeats must be in 1..16")
    tasks = [task_spec(ref, split, repeat_index)
             for split, per_scenario, repeats in
             (("train", train_per_scenario, rare_train_repeats),
              ("test", test_per_scenario, 1))
             for ref, repeat_index in
             _selected(split, per_scenario=per_scenario,
                       rare_repeats=repeats)]
    default_shape = (train_per_scenario == TRAIN_PER_SCENARIO and
                     test_per_scenario == 20 and rare_train_repeats == 8)
    name = (SPEC_NAME if default_shape else
            f"{SPEC_NAME}-train{train_per_scenario}-"
            f"test{test_per_scenario if test_per_scenario is not None else 'all'}-"
            f"rare{rare_train_repeats}")
    return BenchmarkSpec(
        name=name,
        description=(
            "One unrestricted playable v3 JSON shot under the public prompt-v14 "
            "observation. Exact guarded Game.play physics resolves the shot. "
            "Invalid actions and actual first-shot fouls score zero; clean "
            "shots receive 0.90 terminal winner after a fixed 24-simulation "
            "search player continues both seats, plus 0.10 physical successor "
            "quality for breaks, called-pot position, and defensive leaves. "
            "Solver or 40-follow-up-shot cap failures are ungraded errors. "
            "V6 reachable tables cover open/group/late-game, ball-in-hand, "
            "hard cuts and legal breaks. V1 witness-backed post-break defense "
            "and spin-position tables are deliberately sampled more often, "
            "but their private witness shots are absent from the image. "
            "Train/test sources, rack seeds, rule states and table geometries "
            "are disjoint. Full playable games against independent opponents "
            "remain the promotion gate."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=tasks,
    )
