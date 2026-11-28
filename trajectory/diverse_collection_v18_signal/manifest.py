"""Frozen public v5 tables for a full and a lower-power v18 signal screen."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from decision_v10.harness import game_from_state
from diverse_collection_v5.selection import (SELECTION_PATH, V6_SCENARIOS,
                                             selected_state, source_references)
from diverse_collection_v18_signal.protocol import public_state_sha256
from physics_v6.tasks import physical_geometry


HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
VERSION = "v18-exact-live-fixed-prompt-signal-provisional-v3"
SEALED_VERSION = "v18-exact-live-fixed-prompt-signal-sealed-v4"
MODES = ("full1608", "fallback640")
V6_COUNTS = {"train": 7, "test": 4}
V1_COUNTS = {"train": 24, "test": 12}
SAMPLES_PER_PROMPT = 8
# Filled after deterministic local generation; changing source or selection
# bytes requires an explicit new version and a review of the split.
EXPECTED_MANIFEST_SHA256 = "451f750c5ad23750b8a41c6351375b71bd1863657c1306821e6e7e01acb778f7"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _geometry_sha(state: dict) -> str:
    return _sha(_canonical(physical_geometry(state)))


def _source_rows(split: str, scenario: str) -> list[dict]:
    refs = [ref for ref in source_references(split)
            if ref["source"] == "v6" and ref["scenario"] == scenario]
    if len(refs) < 9:
        raise ValueError(f"Too few {split}/{scenario} v6 source tables")
    # The earlier 432-shot v5 screen used the first two references per
    # stratum. Keep this confirmation screen on distinct source tables.
    excluded = {ref["source_task_id"] for ref in refs[:2]}
    return sorted((ref for ref in refs if ref["source_task_id"] not in excluded),
                  key=lambda ref: _sha(
                      f"{VERSION}:{split}:{scenario}:{ref['state_sha256']}".encode()))


def generate_manifest() -> dict:
    """Choose unique racks from the frozen v5 train/test source without witnesses."""
    chosen: dict[str, dict[str, list[dict]]] = {split: {} for split in ("train", "test")}
    used_racks: set[int] = set()
    used_states: set[str] = set()
    used_geometry: set[str] = set()
    for split in ("train", "test"):
        for scenario in V6_SCENARIOS:
            rows = []
            for ref in _source_rows(split, scenario):
                state = selected_state("v6", ref["source_task_id"], split)
                game = game_from_state(state)
                public_sha = public_state_sha256(game)
                geometry_sha = _geometry_sha(state)
                if public_sha != ref["state_sha256"]:
                    raise ValueError("Public prompt identity differs from v5 selection")
                if (state["rack_seed"] in used_racks or public_sha in used_states or
                        geometry_sha in used_geometry):
                    continue
                row = {
                    "split": split, "source": "v6", "source_task_id": ref["source_task_id"],
                    "scenario": scenario, "state_sha256": public_sha,
                    "geometry_sha256": geometry_sha,
                    "rack_seed": state["rack_seed"], "shot_index": state["shot_index"],
                    "phase": state["phase"], "placement": state["placement"],
                    "group": state["group"], "turn": state["turn"],
                    "bucket": ("hard-provisional" if split == "train" and len(rows) < 5
                               else "anchor" if split == "train" else "development"),
                }
                rows.append(row)
                used_racks.add(state["rack_seed"])
                used_states.add(public_sha)
                used_geometry.add(geometry_sha)
                if len(rows) == V6_COUNTS[split]:
                    break
            if len(rows) != V6_COUNTS[split]:
                raise ValueError(f"Cannot fill unique-rack {split}/{scenario} stratum")
            chosen[split][scenario] = rows

    rare: dict[str, list[dict]] = {"train": [], "test": []}
    for split in ("train", "test"):
        for ref in source_references(split):
            if ref["source"] != "v1" or (split == "train" and
                                          ref["scenario"] == "break"):
                continue
            state = selected_state("v1", ref["source_task_id"], split)
            game = game_from_state(state)
            public_sha = public_state_sha256(game)
            geometry_sha = _geometry_sha(state)
            if public_sha != ref["state_sha256"] or state["rack_seed"] in used_racks or \
                    public_sha in used_states or geometry_sha in used_geometry:
                raise ValueError("Rare v1 source overlaps selected v6 or differs")
            rare[split].append({
                "split": split, "source": "v1", "source_task_id": ref["source_task_id"],
                "scenario": state["scenario"], "state_sha256": public_sha,
                "geometry_sha256": geometry_sha, "rack_seed": state["rack_seed"],
                "shot_index": state["shot_index"], "phase": state["phase"],
                "placement": state["placement"], "group": state["group"],
                "turn": state["turn"], "bucket": "rare",
            })
            used_racks.add(state["rack_seed"])
            used_states.add(public_sha)
            used_geometry.add(geometry_sha)
        if len(rare[split]) != V1_COUNTS[split]:
            raise ValueError("Wrong rare v1 source count")

    full = [row for split in ("train", "test") for scenario in V6_SCENARIOS
            for row in chosen[split][scenario]] + rare["train"] + rare["test"]
    # Exploratory breadth sample only: all 15 v6 strata and 35/36 rare states.
    fallback = ([row for scenario in V6_SCENARIOS
                 for row in chosen["train"][scenario][:2]] +
                [chosen["test"][scenario][0] for scenario in V6_SCENARIOS] +
                rare["train"] + rare["test"][:11])
    return {
        "version": VERSION,
        "v5_selection_sha256": _sha(SELECTION_PATH.read_bytes()),
        "selection_rule": "sha256-rank-public-provisional-hard-awaits-240-shot-mining",
        "nominations_pending_mining": True,
        "v17_live_protocol_pending": True,
        "selected_live_profile": None,
        "samples_per_fixed_prompt": SAMPLES_PER_PROMPT,
        "modes": {"full1608": full, "fallback640": fallback},
    }


@lru_cache(maxsize=1)
def manifest() -> dict:
    raw = MANIFEST_PATH.read_bytes()
    if not EXPECTED_MANIFEST_SHA256 or _sha(raw) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("V18 signal manifest bytes differ from pinned SHA-256")
    saved = json.loads(raw)
    if saved.get("version") == VERSION:
        if saved != generate_manifest():
            raise ValueError("V18 provisional manifest differs from frozen public source")
    elif saved.get("version") == SEALED_VERSION:
        _validate_sealed_sources(saved)
    else:
        raise ValueError("Unknown v18 signal manifest version")
    validate_manifest(saved)
    return saved


def _validate_sealed_sources(value: dict) -> None:
    """Recheck every sealed row against public source without mining evidence."""
    for row in value["modes"]["full1608"]:
        state = selected_state(row["source"], row["source_task_id"], row["split"])
        game = game_from_state(state)
        actual = {
            "split": row["split"], "source": row["source"],
            "source_task_id": row["source_task_id"],
            "scenario": state["scenario"],
            "state_sha256": public_state_sha256(game),
            "geometry_sha256": _geometry_sha(state),
            "rack_seed": state["rack_seed"], "shot_index": state["shot_index"],
            "phase": state["phase"], "placement": state["placement"],
            "group": state["group"], "turn": state["turn"],
            "bucket": row["bucket"],
        }
        if row != actual:
            raise ValueError("Sealed v18 row differs from its public source")


def validate_manifest(value: dict) -> None:
    if value.get("version") not in {VERSION, SEALED_VERSION} or \
            set(value.get("modes", {})) != set(MODES):
        raise ValueError("Unexpected v18 manifest version or modes")
    if value["version"] == SEALED_VERSION:
        from diverse_collection_v18_signal.protocol import (
            PILOT_CANDIDATE_PROFILE, PLAYABLE_FIXED_PROFILE, PROFILES)
        required_hashes = ("provisional_manifest_sha256", "mining_report_sha256",
                           "mining_manifest_sha256", "v17_confirm_report_sha256")
        live = value.get("selected_live_profile")
        training = value.get("selected_training_profile")
        promoted = value.get("v17_promotion_passed")
        experimental = value.get("experimental_parent")
        experimental_gate = value.get("experimental_parent_gate")
        foul_rates = (value.get("v17_candidate_foul_rate"),
                      value.get("v17_fixed_foul_rate"),
                      value.get("v17_foul_rate_gap"))
        expected_experimental_checks = {
            "native_200_of_200", "candidate_wins_at_least_70_percent",
            "bootstrap_lower_above_parity", "both_seats_at_least_parity",
            "both_cohorts_at_least_parity", "invalid_shots_no_higher",
            "draws_at_most_four", "nonpromotion_is_foul_regression",
        }
        if (value.get("nominations_pending_mining") is not False or
                value.get("v17_live_protocol_pending") is not False or
                live not in PROFILES or training not in PROFILES or
                type(promoted) is not bool or type(experimental) is not bool or
                not isinstance(experimental_gate, dict) or
                type(experimental_gate.get("passed")) is not bool or
                not isinstance(experimental_gate.get("checks"), dict) or
                set(experimental_gate["checks"]) != expected_experimental_checks or
                any(type(check) is not bool for check in
                    experimental_gate["checks"].values()) or
                experimental_gate["passed"] !=
                all(experimental_gate["checks"].values()) or
                any(type(rate) not in (int, float) or not math.isfinite(rate)
                    for rate in foul_rates) or
                abs(foul_rates[0] - foul_rates[1] - foul_rates[2]) > 1e-6 or
                tuple(experimental_gate.get(key) for key in
                      ("candidate_foul_rate", "fixed_foul_rate", "foul_rate_gap"))
                != foul_rates or
                any(not isinstance(value.get(key), str) or len(value[key]) != 64
                    for key in required_hashes) or
                not value.get("mining_eval_id") or not value.get("v17_confirm_eval_id")):
            raise ValueError("Sealed v18 manifest lacks mining or v17 provenance")
        if promoted:
            if live != PILOT_CANDIDATE_PROFILE or \
                    training != PILOT_CANDIDATE_PROFILE or experimental:
                raise ValueError("Promoted pilot must be both live and training parent")
        elif live != PLAYABLE_FIXED_PROFILE or \
                (training == PILOT_CANDIDATE_PROFILE) != experimental or \
                (experimental and (experimental_gate["passed"] is not True or
                                   foul_rates[2] <= 0)):
            raise ValueError("Experimental pilot may train only behind its v17 gate")
    full = value["modes"]["full1608"]
    fallback = value["modes"]["fallback640"]
    if len(full) != 201 or len(fallback) != 80:
        raise ValueError("Wrong v18 table counts")
    if not {row["state_sha256"] for row in fallback} <= {row["state_sha256"] for row in full}:
        raise ValueError("Fallback is not a subset of the full screen")
    for mode, expected_shots in (("full1608", 1608), ("fallback640", 640)):
        rows = value["modes"][mode]
        if len(rows) * SAMPLES_PER_PROMPT != expected_shots:
            raise ValueError("V18 group/repeat count changed")
        if len({row["rack_seed"] for row in rows}) != len(rows) or \
                len({row["state_sha256"] for row in rows}) != len(rows) or \
                len({row["geometry_sha256"] for row in rows}) != len(rows):
            raise ValueError("V18 duplicate rack, public state or geometry")
        counts = Counter((row["split"], row["scenario"]) for row in rows
                         if row["source"] == "v6")
        expected = {(split, scenario): (V6_COUNTS[split] if mode == "full1608"
                                       else 2 if split == "train" else 1)
                    for split in ("train", "test") for scenario in V6_SCENARIOS}
        if counts != expected or Counter(row["bucket"] for row in full) != \
                {"hard-provisional": 75, "anchor": 30, "development": 60,
                 "rare": 36}:
            raise ValueError("V18 per-stratum shape changed")
        train = {row["rack_seed"] for row in rows if row["split"] == "train"}
        test = {row["rack_seed"] for row in rows if row["split"] == "test"}
        if train & test:
            raise ValueError("V18 train/test rack overlap")


def rows_for(mode: str) -> tuple[dict, ...]:
    if mode not in MODES:
        raise ValueError("Unknown v18 signal mode")
    return tuple(manifest()["modes"][mode])


def row_for(mode: str, split: str, source: str, source_task_id: int) -> dict:
    row = next((row for row in rows_for(mode) if row["split"] == split and
                row["source"] == source and row["source_task_id"] == source_task_id), None)
    if row is None:
        raise ValueError("Task outside pinned v18 screen")
    return row
