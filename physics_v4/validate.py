"""Audit the expanded data before publishing a Trajectory spec."""

from __future__ import annotations

import collections
import hashlib
import json
import time
from pathlib import Path

from physics_v2.engine import legal_targets, validate_task
from physics_v3.harness import evaluate_response as v3_evaluate_response
from physics_v3.prompt import render_prompt as v3_render_prompt
from physics_v3.tasks import TASKS_PATH as V3_TASKS_PATH, make_task
from physics_v4.harness import evaluate_response as v4_evaluate_response, render_prompt as v4_render_prompt
from physics_v4.tasks import DEFAULT_TEST_COUNT, DEFAULT_TRAIN_COUNT, TASKS_PATH, load_task


def audit(path: str | Path = TASKS_PATH) -> dict:
    path = Path(path)
    started = time.monotonic()
    if v4_evaluate_response is not v3_evaluate_response or v4_render_prompt is not v3_render_prompt:
        raise AssertionError("V4 must import the exact v3 prompt and grader")
    raw: dict[str, list[bytes]] = {"train": [], "test": []}
    rows: dict[str, list[dict]] = {"train": [], "test": []}
    for line in path.open("rb"):
        state = json.loads(line)
        split = state["split"]
        if split not in raw or state["id"] != len(raw[split]):
            raise AssertionError(f"Unexpected split or ID: {split}:{state['id']}")
        validate_task(state)
        if state["group"] != state["groups"][state["turn"]]:
            raise AssertionError(f"Wrong active group: {split}:{state['id']}")
        raw[split].append(line)
        rows[split].append(state)
    if len(rows["train"]) != DEFAULT_TRAIN_COUNT or len(rows["test"]) != DEFAULT_TEST_COUNT:
        raise AssertionError("Expected 12,000 train and 300 test states")
    for split, states in rows.items():
        for index, state in enumerate(states):
            if load_task(index, split, path) != state:
                raise AssertionError(f"Incorrect byte index: {split}:{index}")

    v3_raw: dict[str, list[bytes]] = {"train": [], "test": []}
    for line in V3_TASKS_PATH.open("rb"):
        split = json.loads(line)["split"]
        v3_raw[split].append(line)
    if raw["train"][:len(v3_raw["train"])] != v3_raw["train"]:
        raise AssertionError("Original 2,400 train records changed")
    if raw["test"] != v3_raw["test"]:
        raise AssertionError("The 300 held-out v3 test records changed")

    train_seeds = {state["rack_seed"] for state in rows["train"]}
    test_seeds = {state["rack_seed"] for state in rows["test"]}
    if train_seeds & test_seeds:
        raise AssertionError("Train/test rack seed leakage")
    if any(seed % 2 for seed in train_seeds) or any(seed % 2 != 1 for seed in test_seeds):
        raise AssertionError("Rack seed parity mismatch")

    for split, ids in (("train", (0, 2399, 2400, 6000, 11999)),
                       ("test", (0, 149, 299))):
        for index in ids:
            state = rows[split][index]
            if state != make_task(index, split):
                raise AssertionError(f"Nonreproducible generator state: {split}:{index}")

    def position_fingerprint(state: dict) -> bytes:
        return hashlib.sha256(json.dumps(
            (state["phase"], state["placement"], state["group"], state["balls"]),
            sort_keys=True, separators=(",", ":")).encode()).digest()

    def physical_geometry(state: dict) -> tuple:
        """Ignore ball IDs to expose repeated layouts hidden by rack shuffling."""
        return (state["phase"], state["placement"], tuple(sorted(
            (ball["x"], ball["y"]) for ball in state["balls"])))

    fingerprints = [position_fingerprint(state) for state in rows["train"]]
    unique_states = len(set(fingerprints))
    if unique_states < .99 * len(rows["train"]):
        raise AssertionError(f"Train state duplication too high: {unique_states}")
    test_fingerprints = {position_fingerprint(state) for state in rows["test"]}
    if set(fingerprints) & test_fingerprints:
        raise AssertionError("Exact labeled table state overlap between train and test")
    train_geometry = {physical_geometry(state) for state in rows["train"]}
    test_geometry = {physical_geometry(state) for state in rows["test"]}
    geometry_overlap = train_geometry & test_geometry
    regular_geometry_overlap = sum(key[0] == "regular" for key in geometry_overlap)
    if regular_geometry_overlap:
        raise AssertionError("Physical regular table geometry overlaps train and test")
    train = rows["train"]
    regular_train = [state for state in train if state["phase"] == "regular"]
    regular_test = [state for state in rows["test"] if state["phase"] == "regular"]
    summary = {
        "train_states": len(train),
        "test_states": len(rows["test"]),
        "unique_train_positions": unique_states,
        "unique_train_physical_geometries": len(train_geometry),
        "unique_test_physical_geometries": len(test_geometry),
        "train_test_physical_geometry_overlap": len(geometry_overlap),
        "train_test_regular_geometry_overlap": regular_geometry_overlap,
        "train_break_physical_geometries": len({physical_geometry(state) for state in train
                                                if state["phase"] == "break"}),
        "test_break_physical_geometries": len({physical_geometry(state) for state in rows["test"]
                                               if state["phase"] == "break"}),
        "regular_train_eight_only_targets": sum(legal_targets(state) == {"8"}
                                                for state in regular_train),
        "regular_test_eight_only_targets": sum(legal_targets(state) == {"8"}
                                               for state in regular_test),
        "train_rack_seeds": len(train_seeds),
        "test_rack_seeds": len(test_seeds),
        "phase_counts": dict(collections.Counter(s["phase"] for s in train)),
        "placement_counts": dict(collections.Counter(s["placement"] for s in train)),
        "group_counts": dict(collections.Counter(s["group"] for s in train)),
        "remaining_ball_counts": dict(sorted(collections.Counter(
            len(s["balls"]) for s in train).items())),
        "v3_test_sha256": hashlib.sha256(b"".join(raw["test"])).hexdigest(),
        "tasks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tasks_bytes": path.stat().st_size,
        "audit_seconds": round(time.monotonic() - started, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    audit()
