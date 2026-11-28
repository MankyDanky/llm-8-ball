"""Frozen, outcome-blind selection of 15 exploratory v10 training states."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from decision_v10.dataset import (load_pilot_state, load_state, pilot_count,
                                  split_count, state_fingerprint,
                                  verify_pilot_source)


ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).resolve().with_name("selection.json")
SELECTION_SHA256 = "d1fbed1fe07e1424ac4eddb37c4025090d74ff9f7b2fd1d6c334baa9acb8911f"
SCENARIO_SEAT_QUOTAS = {
    "broad_open": (2, 1),
    "broad_solids": (1, 1),
    "last2_solids": (1, 1),
    "last2_stripes": (1, 2),
    "bih_solids": (1, 1),
    "bih_stripes": (2, 1),
}
STATES = sum(sum(quota) for quota in SCENARIO_SEAT_QUOTAS.values())


def _balls_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda row: row["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def _geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((row["x"], row["y"]) for row in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


@lru_cache(maxsize=1)
def verify_selection() -> tuple[dict, ...]:
    """Pin every source ID, actor seat, scenario, rack, and physical state."""
    verify_pilot_source()
    if hashlib.sha256(SELECTION.read_bytes()).hexdigest() != SELECTION_SHA256:
        raise ValueError("Hard-state selection manifest differs from frozen review")
    manifest = json.loads(SELECTION.read_text())
    if (manifest.get("version") != "search-guided-hard-v1-selection" or
            manifest.get("source_split") != "train" or
            manifest.get("scenario_seat_quotas") !=
            {key: list(value) for key, value in SCENARIO_SEAT_QUOTAS.items()}):
        raise ValueError("Hard-state selection identity changed")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != STATES:
        raise ValueError("Hard-state selection needs exactly 15 rows")
    counts: Counter[tuple[str, int]] = Counter()
    pilot_ids: set[int] = set()
    source_ids: set[int] = set()
    racks: set[int] = set()
    hashes: set[str] = set()
    for index, row in enumerate(entries):
        if not isinstance(row, dict) or row.get("id") != index:
            raise ValueError("Hard-state row IDs must be contiguous")
        pilot_id = row.get("pilot_id")
        if type(pilot_id) is not int or not 0 <= pilot_id < pilot_count("train"):
            raise ValueError("Hard-state pilot ID is outside the train split")
        source = load_pilot_state(pilot_id, "train")
        expected = {
            "id": index, "pilot_id": pilot_id,
            "source_id": source["source_id"],
            "scenario": source["scenario"], "seat": source["turn"],
            "rack_seed": source["rack_seed"],
            "state_sha256": source["state_sha256"],
        }
        if row != expected:
            raise ValueError(f"Hard-state row {index} differs from frozen v10 source")
        counts[source["scenario"], source["turn"]] += 1
        pilot_ids.add(pilot_id)
        source_ids.add(source["source_id"])
        racks.add(source["rack_seed"])
        hashes.add(source["state_sha256"])
    if (len(pilot_ids) != STATES or len(source_ids) != STATES or
            len(racks) != STATES or len(hashes) != STATES or
            counts != Counter({(scenario, seat): quota[seat]
                               for scenario, quota in SCENARIO_SEAT_QUOTAS.items()
                               for seat in (0, 1)})):
        raise ValueError("Hard-state selection duplicates a rack or breaks its balance")
    return tuple(entries)


def load_selected_state(state_id: int, split: str) -> dict:
    """Expose a train-source state as an explicitly named eval task.

    ``split`` names the managed task partition. The underlying physical row
    always comes from v10 train; no held-out source state is copied here.
    """
    if split not in ("train", "test") or type(state_id) is not int or \
            not 0 <= state_id < STATES:
        raise ValueError("Unknown hard-state task identity")
    row = verify_selection()[state_id]
    state = load_pilot_state(row["pilot_id"], "train")
    state["id"] = state_id
    state["split"] = split
    state["source_split"] = "train"
    state["source_pilot_id"] = row["pilot_id"]
    return state


@lru_cache(maxsize=1)
def audit_holdouts() -> dict:
    """Recompute selection without model results; reject all held-out overlap.

    v10's full 1,200-row test split and every other workspace JSONL physical
    dataset are treated as excluded. Ball-ID and unlabeled geometry hashes
    catch overlaps even when those files lack a full pool rule state.
    """
    entries = verify_selection()
    full: set[str] = set()
    balls: set[str] = set()
    geometry: set[str] = set()
    rows_checked = 0

    def add(row: dict) -> None:
        nonlocal rows_checked
        ball_rows = row.get("balls")
        if not isinstance(ball_rows, list):
            return
        rows_checked += 1
        balls.add(_balls_hash(ball_rows))
        geometry.add(_geometry_hash(ball_rows))
        if all(name in row for name in ("phase", "placement", "turn", "groups")):
            full.add(state_fingerprint(row))

    for source_id in range(split_count("test")):
        add(load_state(source_id, "test"))
    files_checked = 0
    for path in sorted(ROOT.rglob("*.jsonl")):
        if path == ROOT / "physics_v6" / "tasks.jsonl" or \
                any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        file_rows = 0
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, dict) and isinstance(row.get("balls"), list):
                    add(row)
                    file_rows += 1
        files_checked += bool(file_rows)
    if rows_checked < 1200 or files_checked < 10:
        raise ValueError("Holdout audit inspected too little physical data")

    def eligible(state: dict) -> bool:
        return (state["state_sha256"] not in full and
                _balls_hash(state["balls"]) not in balls and
                _geometry_hash(state["balls"]) not in geometry)

    chosen: list[int] = []
    used_racks: set[int] = set()
    for scenario, quota in SCENARIO_SEAT_QUOTAS.items():
        candidates = []
        for pilot_id in range(pilot_count("train")):
            state = load_pilot_state(pilot_id, "train")
            if state["scenario"] != scenario or not eligible(state):
                continue
            rank = hashlib.sha256(
                f"hard-cal-v1:{scenario}:{state['state_sha256']}".encode()
            ).hexdigest()
            candidates.append((rank, pilot_id, state["turn"], state["rack_seed"]))
        candidates.sort()
        for seat in (0, 1):
            taken = 0
            for _, pilot_id, actor_seat, rack_seed in candidates:
                if actor_seat != seat or rack_seed in used_racks:
                    continue
                chosen.append(pilot_id)
                used_racks.add(rack_seed)
                taken += 1
                if taken == quota[seat]:
                    break
            if taken != quota[seat]:
                raise ValueError(f"Too few disjoint train states for {scenario}, seat {seat}")
    if chosen != [row["pilot_id"] for row in entries]:
        raise ValueError("Frozen hard-state selection differs from outcome-blind rank rule")
    return {
        "v10_test_states_checked": split_count("test"),
        "other_physical_files_checked": files_checked,
        "all_excluded_physical_rows_checked": rows_checked,
        "selected_unique_racks": len(used_racks),
        "selected_actor_seats": {str(seat): sum(row["seat"] == seat for row in entries)
                                 for seat in (0, 1)},
        "selected_group_counts": {
            "open": sum(row["scenario"] == "broad_open" for row in entries),
            "solids": sum(row["scenario"].endswith("solids") for row in entries),
            "stripes": sum(row["scenario"].endswith("stripes") for row in entries),
        },
        "hash_disjoint": True,
    }
