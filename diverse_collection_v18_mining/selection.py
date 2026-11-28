"""Freeze eight geometry-diverse v5 train tables in each v6 stratum.

Only public pre-shot positions and rack identities enter this selection. The
held-out v5 split and any private witness actions are never used to rank tables.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from diverse_collection_v5.selection import (SOURCE_SHA256, V6_SCENARIOS,
                                             load_reference, source_references)
from physics_v2.engine import TABLE
from physics_v6.tasks import physical_geometry


MANIFEST_PATH = Path(__file__).with_name("manifest.json")
VERSION = "diverse-v18-train-mining-v1"
PER_STRATUM = 8
IDS = ("cue", *(str(i) for i in range(1, 16)))


def _rank(ref: dict) -> str:
    return hashlib.sha256(
        f"v18-mining-v1/{ref['scenario']}/{ref['source_task_id']}".encode()
    ).hexdigest()


def geometry_features(state: dict) -> tuple[float, ...]:
    """A normalized ball occupancy/position embedding for farthest-point pick."""
    balls = {ball["id"]: ball for ball in state["balls"]}
    values: list[float] = []
    for ball_id in IDS:
        ball = balls.get(ball_id)
        if ball is None:
            values.extend((0.0, 0.0, 0.0))
        else:
            weight = 2.0 if ball_id == "cue" else 1.0
            values.extend((weight * .5, weight * ball["x"] / TABLE.w,
                           weight * ball["y"] / TABLE.l))
    return tuple(values)


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.fsum((x - y) ** 2 for x, y in zip(a, b))


def make_manifest() -> dict:
    by_scenario = defaultdict(list)
    for ref in source_references("train"):
        if ref["source"] == "v6":
            by_scenario[ref["scenario"]].append(ref)
    if set(by_scenario) != set(V6_SCENARIOS):
        raise ValueError("V5 training strata changed")
    selected: dict[str, list[dict]] = {}
    global_racks: set[int] = set()
    global_states: set[str] = set()
    global_geometry: set[tuple] = set()
    for scenario in V6_SCENARIOS:
        refs = by_scenario[scenario]
        if len(refs) != 400:
            raise ValueError(f"V5 {scenario} train count changed")
        available = []
        for ref in refs:
            state = load_reference(ref, split="train")
            available.append((ref, geometry_features(state), physical_geometry(state)))
        # The first stable-hash draw avoids seeding every stratum at an extreme.
        first = min((row for row in available if row[0]["rack_seed"] not in global_racks),
                    key=lambda row: _rank(row[0]))
        chosen = [first]
        used_racks = {first[0]["rack_seed"]}
        used_states = {first[0]["state_sha256"]}
        used_geometry = {first[2]}
        while len(chosen) < PER_STRATUM:
            eligible = [row for row in available
                        if row[0]["rack_seed"] not in global_racks | used_racks
                        and row[0]["state_sha256"] not in global_states | used_states
                        and row[2] not in global_geometry | used_geometry]
            if not eligible:
                raise ValueError(f"Insufficient distinct racks and geometry for {scenario}")
            # Choose the table farthest from its nearest selected peer. A
            # stable source hash resolves equal-distance ties.
            next_row = max(eligible, key=lambda row: (
                min(_distance(row[1], old[1]) for old in chosen),
                _rank(row[0])))
            chosen.append(next_row)
            used_racks.add(next_row[0]["rack_seed"])
            used_states.add(next_row[0]["state_sha256"])
            used_geometry.add(next_row[2])
        selected[scenario] = [row[0] for row in chosen]
        global_racks |= used_racks
        global_states |= used_states
        global_geometry |= used_geometry
    rows = [ref for scenario in V6_SCENARIOS for ref in selected[scenario]]
    if len(rows) != 120 or len(global_racks) != 120 or len(global_states) != 120:
        raise ValueError("V18 mining manifest lost its 120 unique train tables")
    return {"version": VERSION, "train_split_only": True,
            "source_sha256": SOURCE_SHA256,
            "candidate_ids_by_scenario": {
                scenario: [ref["source_task_id"] for ref in selected[scenario]]
                for scenario in V6_SCENARIOS},
            "tables": rows,
            "audit": {"train_tables": 120, "train_strata": 15,
                      "unique_racks": 120, "unique_states": 120,
                      "unique_physical_geometries": 120,
                      "test_tables_used_for_ranking": 0}}


@lru_cache(maxsize=1)
def manifest() -> dict:
    saved = json.loads(MANIFEST_PATH.read_text())
    if saved.get("version") != VERSION or saved.get("source_sha256") != SOURCE_SHA256 or \
            saved.get("train_split_only") is not True or \
            len(saved.get("tables", [])) != 120:
        raise ValueError("Frozen v18 mining manifest identity changed")
    return saved


def verify_manifest() -> dict:
    saved = manifest()
    if make_manifest() != saved:
        raise ValueError("Frozen v18 mining selection differs from v5 source")
    return saved


def pinned_state(source_task_id: int) -> dict:
    if type(source_task_id) is not int:
        raise ValueError("Invalid v18 source task identity")
    ref = next((row for row in manifest()["tables"]
                if row["source_task_id"] == source_task_id), None)
    if ref is None:
        raise ValueError("Task is outside frozen v18 train-only mining selection")
    return load_reference(ref, split="train")
