"""Frozen, balanced source references for the broad v5 shot curriculum.

The source JSONL files contain only public pre-shot tables. In particular, the
v1 witness actions used to select rare states are not included in this module
or its staged runtime. Selection is deterministic, but the generated manifest
pins each selected rule state so an image cannot silently change a task.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from decision_v10.dataset import state_fingerprint
from diverse_collection_v1.dataset import load_state as load_v1_state
from physics_v6.tasks import (TASKS_PATH as V6_TASKS_PATH,
                              load_task as load_v6_task,
                              physical_geometry)


ROOT = Path(__file__).resolve().parents[1]
SELECTION_PATH = Path(__file__).with_name("selection.json")
V1_TASKS_PATH = ROOT / "diverse_collection_v1" / "tasks.jsonl"
V1_MANIFEST_PATH = ROOT / "diverse_collection_v1" / "manifest.json"
V6_INDEX_PATH = V6_TASKS_PATH.with_name("tasks.index.json")
SOURCE_SHA256 = {
    "physics_v6/tasks.jsonl": "77485f0267200ef0831231f81ff788f910b10e78347b81b2721655914e4e69dd",
    "physics_v6/tasks.index.json": "8dc593eef8b0e6f708c9e6893677854629c020fcdc012483e927dae330fea80a",
    "diverse_collection_v1/tasks.jsonl": "f9687f448a5a655f83987c377c6088535a2807d5fb35b8d79a3e2c946d22475f",
    "diverse_collection_v1/manifest.json": "230d70b97fa1a0ed0e16fbfde688caa544200ba68f86e038e7399a9749dc234b",
}
V6_SCENARIOS = (
    "broad_open", "broad_solids", "broad_stripes", "eight_solids",
    "eight_stripes", "last1_solids", "last1_stripes", "last2_solids",
    "last2_stripes", "bih_open", "bih_solids", "bih_stripes",
    "hard_no_clear", "hard_cut", "break",
)
TRAIN_PER_SCENARIO = 400
RARE_SCENARIOS = ("safety", "position")
V1_COUNTS = {"train": {"break": 12, "safety": 12, "position": 12},
             "test": {"break": 4, "safety": 4, "position": 4}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_source_files() -> None:
    """Run at staging time, before source bytes enter an uploaded image."""
    for relative, expected in SOURCE_SHA256.items():
        path = ROOT / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Frozen v5 source changed: {relative}")


def _reference(source: str, row: dict) -> dict:
    return {"source": source, "source_task_id": row["id"],
            "scenario": row["scenario"],
            "state_sha256": row.get("state_sha256") or state_fingerprint(row),
            "rack_seed": row["rack_seed"]}


def make_selection() -> dict:
    """Deterministically choose 400 distinct tables from each v6 train stratum."""
    verify_source_files()
    v6: dict[str, dict[str, list[dict]]] = {
        split: defaultdict(list) for split in ("train", "test")
    }
    with V6_TASKS_PATH.open() as handle:
        for line in handle:
            row = json.loads(line)
            v6[row["split"]][row["scenario"]].append(_reference("v6", row))
    if set(v6["train"]) != set(V6_SCENARIOS) or set(v6["test"]) != set(V6_SCENARIOS):
        raise ValueError("V6 source strata differ from the pinned curriculum")

    def rank(ref: dict) -> str:
        key = f"v5-train-{ref['scenario']}-{ref['source_task_id']}"
        return hashlib.sha256(key.encode()).hexdigest()

    chosen_train = {scenario: sorted(v6["train"][scenario], key=rank)[:TRAIN_PER_SCENARIO]
                    for scenario in V6_SCENARIOS}
    if any(len(rows) != TRAIN_PER_SCENARIO for rows in chosen_train.values()):
        raise ValueError("V6 source lacks a full train stratum")
    # Interleave rather than concatenate categories; prefix subsets stay
    # balanced for diagnostics and early pilot specs.
    train = [chosen_train[scenario][rank_index]
             for rank_index in range(TRAIN_PER_SCENARIO)
             for scenario in V6_SCENARIOS]
    test = sorted((ref for rows in v6["test"].values() for ref in rows),
                  key=lambda ref: ref["source_task_id"])

    # The v1 regular states have actual private selection witnesses for legal
    # defense and useful side-spin position. Keep source IDs and split intact.
    v1 = {split: [] for split in ("train", "test")}
    for split, counts in V1_COUNTS.items():
        for source_id in range(sum(counts.values())):
            row = load_v1_state(source_id, split)
            v1[split].append(_reference("v1", row))
        if Counter(ref["scenario"] for ref in v1[split]) != counts:
            raise ValueError("V1 rare-state source counts changed")

    all_train, all_test = train + v1["train"], test + v1["test"]
    train_seeds = {ref["rack_seed"] for ref in all_train}
    test_seeds = {ref["rack_seed"] for ref in all_test}
    if train_seeds & test_seeds:
        raise ValueError("V5 train/test rack seed leakage")
    train_fingerprints = {ref["state_sha256"] for ref in all_train}
    test_fingerprints = {ref["state_sha256"] for ref in all_test}
    if len(train_fingerprints) != len(all_train) or len(test_fingerprints) != len(all_test) or \
            train_fingerprints & test_fingerprints:
        raise ValueError("V5 duplicate or cross-split rule state")
    train_geometry = {physical_geometry(load_reference(ref, split="train", verify=False))
                      for ref in all_train}
    test_geometry = {physical_geometry(load_reference(ref, split="test", verify=False))
                     for ref in all_test}
    if len(train_geometry) != len(all_train) or len(test_geometry) != len(all_test) or \
            train_geometry & test_geometry:
        raise ValueError("V5 duplicate or cross-split physical table")
    return {"version": "diverse-collection-v5", "source_sha256": SOURCE_SHA256,
            "train": all_train, "test": all_test,
            "audit": {"train_unique_states": len(all_train),
                      "test_unique_states": len(all_test),
                      "train_unique_racks": len(train_seeds),
                      "test_unique_racks": len(test_seeds),
                      "cross_split_state_overlap": 0,
                      "cross_split_geometry_overlap": 0,
                      "cross_split_rack_overlap": 0}}


@lru_cache(maxsize=1)
def selection() -> dict:
    selected = json.loads(SELECTION_PATH.read_text())
    if selected.get("version") != "diverse-collection-v5" or \
            selected.get("source_sha256") != SOURCE_SHA256:
        raise ValueError("V5 selection source identity changed")
    for split, count in (("train", 6000 + 36), ("test", 1200 + 12)):
        if len(selected.get(split, [])) != count:
            raise ValueError(f"Wrong number of v5 {split} references")
    return selected


def source_references(split: str) -> tuple[dict, ...]:
    if split not in {"train", "test"}:
        raise ValueError("Unknown split")
    return tuple(selection()[split])


def load_reference(ref: dict, *, split: str, verify: bool = True) -> dict:
    source = ref["source"]
    source_id = ref["source_task_id"]
    if source == "v6":
        state = load_v6_task(source_id, split)
    elif source == "v1":
        state = load_v1_state(source_id, split)
    else:
        raise ValueError(f"Unknown source: {source}")
    actual = state_fingerprint(state)
    if verify and (state["scenario"] != ref["scenario"] or
                   actual != ref["state_sha256"] or
                   state["rack_seed"] != ref["rack_seed"]):
        raise ValueError(f"V5 source state mismatch: {split}:{source}:{source_id}")
    if state["group"] != state["groups"][state["turn"]]:
        raise ValueError("Active group does not match turn")
    return {**state, "state_sha256": actual, "source": source,
            "source_task_id": source_id}


def selected_state(source: str, source_task_id: int, split: str) -> dict:
    """Load one pinned public pre-shot state, including complete game rules."""
    if type(source_task_id) is not int or split not in {"train", "test"}:
        raise ValueError("Invalid v5 source identity")
    refs = (ref for ref in source_references(split)
            if ref["source"] == source and ref["source_task_id"] == source_task_id)
    ref = next(refs, None)
    if ref is None:
        raise ValueError(f"Task is outside the frozen v5 selection: {split}:{source}:{source_task_id}")
    return load_reference(ref, split=split)
