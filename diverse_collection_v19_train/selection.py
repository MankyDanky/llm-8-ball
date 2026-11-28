"""Public-only 474-state pilot and 72 disjoint development tables.

The five screened hard tables and two anchors per v6 stratum are retained.
Additional hard tables have poor approximate direct-shot geometry; anchors
use a stable uniform hash. This ranking uses neither witness actions nor
held-out model rewards. All source states remain the frozen v5 records.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from diverse_collection_v5.selection import (SELECTION_PATH, V6_SCENARIOS,
                                              selected_state, source_references)
from diverse_collection_v18_signal.manifest import (MANIFEST_PATH as SIGNAL_PATH,
                                                     rows_for as signal_rows_for)
from physics_v2.engine import TABLE
from physics_v6.tasks import physical_geometry


HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
VERSION = "v19-broad-full-control-curriculum-v1"
# Keep the v18 public-geometry/anchor ranking so this revision changes only
# sampling weights. The original failed v18 screen and its task identities stay fixed.
SELECTION_SEED_VERSION = "v18-broad-full-control-curriculum-v1"
QUALIFIED_REPEATS = 6
ORIGINAL_WEIGHTED_GATE = "weighted_474_state_curriculum_signal_at_least_30pct"
TRAIN_V6_PER_STRATUM = 30
HARD_PER_STRATUM = 20
ANCHOR_PER_STRATUM = 10
DEV_V6_PER_STRATUM = 4
RARE_TRAIN = 24
RARE_DEV = 12


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _rank(ref: dict, role: str) -> str:
    return _sha(f"{SELECTION_SEED_VERSION}/{role}/{ref['scenario']}/{ref['state_sha256']}".encode())


def _geometry_sha(state: dict) -> str:
    raw = json.dumps(physical_geometry(state), sort_keys=True,
                     separators=(",", ":")).encode()
    return _sha(raw)


def _difficulty(state: dict) -> float:
    """Small public-geometry proxy; higher means no short straight pot.

    It is only a ranking aid for unscreened tables, never a reward or an
    action constraint. Breaks lack a target group and are hash ranked.
    """
    if state["phase"] == "break":
        return 0.0
    by_id = {ball["id"]: ball for ball in state["balls"]}
    cue = by_id.get("cue")
    if cue is None:
        return 0.0
    group = state["group"]
    if group == "solids":
        legal = {str(i) for i in range(1, 8)}
    elif group == "stripes":
        legal = {str(i) for i in range(9, 16)}
    else:
        legal = {str(i) for i in range(1, 16)}
    targets = [ball for ball in state["balls"] if ball["id"] in legal]
    if not targets and "8" in by_id:
        targets = [by_id["8"]]
    if not targets:
        return 0.0
    pocket_centers = [p.center for p in TABLE.pockets.values()]
    return round(min(
        math.hypot(ball["x"] - cue["x"], ball["y"] - cue["y"]) +
        min(math.hypot(ball["x"] - pocket[0], ball["y"] - pocket[1])
            for pocket in pocket_centers)
        for ball in targets), 6)


def _entry(ref: dict, *, split: str, role: str, signal: bool = False) -> dict:
    state = selected_state(ref["source"], ref["source_task_id"], split)
    if state["state_sha256"] != ref["state_sha256"] or \
            state["rack_seed"] != ref["rack_seed"]:
        raise ValueError("V5 source state differs from frozen public reference")
    return {"split": split, "source": ref["source"],
            "source_task_id": ref["source_task_id"],
            "scenario": ref["scenario"], "rack_seed": ref["rack_seed"],
            "state_sha256": ref["state_sha256"],
            "geometry_sha256": _geometry_sha(state),
            "role": role, "from_signal_screen": signal,
            "phase": state["phase"], "placement": state["placement"],
            "turn": state["turn"], "group": state["group"],
            "shot_index": state["shot_index"]}


def _row_key(row: dict) -> str:
    return f"{row['split']}/{row['source']}/{row['source_task_id']}"


def qualified_from_regrade(summary: dict) -> frozenset[str]:
    """Select v19 signal-bearing states under the offline dual reward."""
    groups = summary.get("per_state")
    gates = summary.get("gates", {})
    if not isinstance(groups, list) or len(groups) != 201 or \
            summary.get("native_actions_regraded") != 1608 or \
            summary.get("version") != "v19-dual-outcome-offline-signal-v1" or \
            summary.get("original_v18_signal_gates_pass") is not False or \
            summary.get("original_v18_failed_gate") != ORIGINAL_WEIGHTED_GATE or \
            summary.get("all_gates_pass") is not True or \
            type(gates) is not dict or len(gates) != 4 or \
            set(gates.values()) != {True}:
        raise ValueError("V19 dual-reward exact-prompt regrade did not pass")
    keys = [_row_key(row) for row in groups]
    if len(set(keys)) != 201:
        raise ValueError("Signal report has duplicate prompt groups")
    qualified = frozenset(_row_key(row) for row in groups
                          if row["split"] == "train" and
                          row["bucket"] in {"hard", "hard-provisional", "rare"} and
                          row["eligible_joint_signal"] is True)
    return qualified


def generate_manifest(qualified_signal_keys: frozenset[str] = frozenset()) -> dict:
    signal = signal_rows_for("full1608")
    signal_lookup = {(r["split"], r["source"], r["source_task_id"]): r
                     for r in signal}
    refs = {split: source_references(split) for split in ("train", "test")}
    refs_by_key = {(split, r["source"], r["source_task_id"]): r
                   for split, group in refs.items() for r in group}
    used_racks: set[int] = set()
    used_states: set[str] = set()
    used_geometry: set[str] = set()
    selected: list[dict] = []

    def take(ref: dict, split: str, role: str, *, screen: bool = False) -> bool:
        key = (split, ref["source"], ref["source_task_id"])
        if key not in refs_by_key:
            raise ValueError("Signal task is outside v5 public source")
        row = _entry(ref, split=split, role=role, signal=screen)
        if screen:
            pinned = signal_lookup.get(key)
            if pinned is None or any(row[field] != pinned[field]
                                     for field in ("state_sha256", "rack_seed",
                                                   "geometry_sha256", "scenario")):
                raise ValueError("Signal screen identity changed")
        if row["rack_seed"] in used_racks or row["state_sha256"] in used_states or \
                row["geometry_sha256"] in used_geometry:
            return False
        selected.append(row)
        used_racks.add(row["rack_seed"])
        used_states.add(row["state_sha256"])
        used_geometry.add(row["geometry_sha256"])
        return True

    # Screen identities are fixed first; never let unscreened choices displace them.
    for scenario in V6_SCENARIOS:
        group = [r for r in signal if r["source"] == "v6" and
                 r["scenario"] == scenario and r["split"] == "train"]
        if Counter("hard" if r["bucket"].startswith("hard") else r["bucket"]
                   for r in group) != {"hard": 5, "anchor": 2}:
            raise ValueError("Signal needs five hard and two anchor train rows per stratum")
        for row in group:
            role = "hard" if row["bucket"].startswith("hard") else "anchor"
            if not take(row, "train", role, screen=True):
                raise ValueError("Duplicate screened training geometry")
    for row in signal:
        if row["source"] == "v1" and row["split"] == "train":
            if not take(row, "train", "rare", screen=True):
                raise ValueError("Duplicate screened rare training geometry")
    for row in signal:
        if row["split"] == "test":
            if not take(row, "test", "development", screen=True):
                raise ValueError("Duplicate screened development geometry")

    # The other 15 hard tables per stratum are public-geometry ranked; anchors
    # retain a stable hash-ranked coverage sample. Neither uses screen grades.
    for scenario in V6_SCENARIOS:
        candidates = [r for r in refs["train"] if r["source"] == "v6" and
                      r["scenario"] == scenario and
                      ("train", "v6", r["source_task_id"]) not in signal_lookup]
        ranked = sorted(candidates,
                        key=lambda r: (-_difficulty(selected_state(
                            "v6", r["source_task_id"], "train")), _rank(r, "hard")))
        hard = 0
        for ref in ranked:
            if take(ref, "train", "hard"):
                hard += 1
            if hard == HARD_PER_STRATUM - 5:
                break
        if hard != HARD_PER_STRATUM - 5:
            raise ValueError(f"Insufficient public hard tables for {scenario}")
        anchors = 0
        for ref in sorted(candidates, key=lambda r: _rank(r, "anchor")):
            if take(ref, "train", "anchor"):
                anchors += 1
            if anchors == ANCHOR_PER_STRATUM - 2:
                break
        if anchors != ANCHOR_PER_STRATUM - 2:
            raise ValueError(f"Insufficient anchor tables for {scenario}")

    screened_hard_or_rare = {_row_key(r) for r in selected if
                             r["from_signal_screen"] and r["split"] == "train" and
                             r["role"] in {"hard", "rare"}}
    if not qualified_signal_keys <= screened_hard_or_rare:
        raise ValueError("Repeat qualification includes an unscreened/non-hard task")
    for row in selected:
        row["repeats"] = QUALIFIED_REPEATS if _row_key(row) in qualified_signal_keys else 1
    result = {"version": VERSION, "signal_manifest_sha256": _sha(SIGNAL_PATH.read_bytes()),
              "v5_selection_sha256": _sha(SELECTION_PATH.read_bytes()),
              "selection_rule": "screened-hard-plus-public-distance-hard-and-hash-anchors",
              "selection_seed_version": SELECTION_SEED_VERSION,
              "revision_reason": "post-v18-screen: original three-repeat weighted gate failed",
              "qualified_repeats": QUALIFIED_REPEATS,
              "sealed_300_state_eval": "requires_new_disjoint_test_racks",
              "qualified_signal_keys": sorted(qualified_signal_keys),
              "rows": selected}
    validate_manifest(result)
    return result


def validate_manifest(value: dict) -> None:
    if value.get("version") != VERSION or not isinstance(value.get("rows"), list):
        raise ValueError("Invalid v19 training manifest")
    rows = value["rows"]
    counts = Counter((r["split"], r["role"], r["scenario"])
                     for r in rows if r["source"] == "v6")
    for scenario in V6_SCENARIOS:
        if any(counts[(split, role, scenario)] != n for split, role, n in
               (("train", "hard", 20), ("train", "anchor", 10),
                ("test", "development", 4))):
            raise ValueError(f"Wrong v19 per-stratum count for {scenario}")
    screened_qualified = set(value.get("qualified_signal_keys", []))
    screened_repeatable = {_row_key(r) for r in rows if
                           r["from_signal_screen"] and r["split"] == "train" and
                           r["role"] in {"hard", "rare"}}
    if (len(rows) != 546 or
            Counter((r["split"], r["role"]) for r in rows if r["source"] == "v1") !=
            {("train", "rare"): RARE_TRAIN, ("test", "development"): RARE_DEV} or
            len({(r["split"], r["source"], r["source_task_id"]) for r in rows}) != len(rows) or
            len({r["rack_seed"] for r in rows}) != len(rows) or
            len({r["state_sha256"] for r in rows}) != len(rows) or
            len({r["geometry_sha256"] for r in rows}) != len(rows) or
            value.get("selection_seed_version") != SELECTION_SEED_VERSION or
            value.get("qualified_repeats") != QUALIFIED_REPEATS or
            any(r.get("repeats") != (QUALIFIED_REPEATS if _row_key(r) in screened_qualified else 1)
                for r in rows) or
            not screened_qualified <= screened_repeatable):
        raise ValueError("V19 manifest has missing or overlapping physical tables")


@lru_cache(maxsize=1)
def manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise ValueError("V19 training curriculum is not frozen")
    saved = json.loads(MANIFEST_PATH.read_text())
    validate_manifest(saved)
    if saved != generate_manifest(frozenset(saved["qualified_signal_keys"])):
        raise ValueError("Frozen v19 curriculum differs from public source")
    return saved


def rows_for(role: str) -> tuple[dict, ...]:
    if role not in {"hard", "anchor", "rare", "development", "train"}:
        raise ValueError("Unknown v19 training role")
    rows = manifest()["rows"]
    return tuple(r for r in rows if
                 (r["split"] == "train" if role == "train" else r["role"] == role))


def pinned_state(split: str, source: str, source_task_id: int) -> dict:
    row = next((r for r in manifest()["rows"] if r["split"] == split and
                r["source"] == source and r["source_task_id"] == source_task_id), None)
    if row is None:
        raise ValueError("Task outside frozen v19 training manifest")
    state = selected_state(source, source_task_id, split)
    if state["state_sha256"] != row["state_sha256"] or \
            state["rack_seed"] != row["rack_seed"] or \
            _geometry_sha(state) != row["geometry_sha256"]:
        raise ValueError("Frozen v18 physical state changed")
    return state
