"""Load reachable game states and the frozen, seed-diverse pilot selection.

The materialized v6 data contains positions reached in actual playable games,
including the turn, both groups, ball-in-hand status, and shot index. Its train
and test rack seeds are disjoint. Break examples are regenerated from the
current playable rack builder so the policy cannot repeat the old fixed-rack
eight-on-break exploit.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task
from play.rack import make_varied_break


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROWS = ROOT / "physics_v6" / "tasks.jsonl"
SOURCE_INDEX = ROOT / "physics_v6" / "tasks.index.json"
PILOT_SELECTION = Path(__file__).resolve().with_name("pilot_selection.json")
BREAK_SEED_BASE = {"train": 1_800_000_000, "test": 1_900_000_000}


@lru_cache(maxsize=1)
def _offsets() -> dict[str, list[int]]:
    offsets = json.loads(SOURCE_INDEX.read_text())
    if set(offsets) != {"train", "test"} or any(not value for value in offsets.values()):
        raise ValueError("Decision source needs nonempty train and test splits")
    return offsets


def split_count(split: str) -> int:
    if split not in BREAK_SEED_BASE:
        raise ValueError("Unknown decision split")
    return len(_offsets()[split])


@lru_cache(maxsize=1)
def pilot_selection() -> dict[str, list[int]]:
    """Read the immutable 750/75 source-index mapping in scenario cycles."""
    manifest = json.loads(PILOT_SELECTION.read_text())
    if (manifest.get("version") != "decision-v10-pilot-selection-1" or
            set(manifest.get("selection", {})) != {"train", "test"} or
            len(manifest["selection"]["train"]) != 750 or
            len(manifest["selection"]["test"]) != 75 or
            len(set(manifest["scenarios"])) != 15):
        raise ValueError("Invalid frozen decision-v10 selection")
    for split, indices in manifest["selection"].items():
        if (len(set(indices)) != len(indices) or
                any(type(index) is not int or not 0 <= index < split_count(split)
                    for index in indices)):
            raise ValueError(f"Invalid {split} source IDs in decision-v10 selection")
    return manifest["selection"]


def verify_pilot_source() -> None:
    """Fail staging if either materialized source file changed after selection."""
    expected = json.loads(PILOT_SELECTION.read_text())["source_sha256"]
    for name, path in (("tasks.jsonl", SOURCE_ROWS),
                       ("tasks.index.json", SOURCE_INDEX)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected.get(name) != actual:
            raise ValueError(f"Decision pilot source {name} differs from frozen selection")


def pilot_count(split: str) -> int:
    if split not in BREAK_SEED_BASE:
        raise ValueError("Unknown decision split")
    return len(pilot_selection()[split])


def state_fingerprint(state: dict) -> str:
    """Hash the rule state and physical table without dataset metadata."""
    canonical = {
        "phase": state["phase"], "placement": state["placement"],
        "turn": state["turn"], "groups": state["groups"],
        "balls": sorted(state["balls"], key=lambda ball: ball["id"]),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def load_state(task_id: int, split: str) -> dict:
    """Return one complete, validated pre-shot game state.

    Only break rows change physical geometry. Their row IDs select distinct
    deterministic rack seeds in namespaces disjoint from all earlier tests.
    Regular positions retain the v6 dataset's actual game history state.
    """
    count = split_count(split)
    if type(task_id) is not int or not 0 <= task_id < count:
        raise ValueError(f"Decision task outside {split} split")
    with SOURCE_ROWS.open("rb") as handle:
        handle.seek(_offsets()[split][task_id])
        state = json.loads(handle.readline())
    if state.get("id") != task_id or state.get("split") != split:
        raise ValueError("Corrupt decision source index")
    state = {**state, "balls": [ball.copy() for ball in state["balls"]],
             "groups": list(state["groups"])}
    if state["scenario"] == "break":
        seed = BREAK_SEED_BASE[split] + task_id
        rack = make_varied_break(seed)
        state.update(phase="break", placement="behind_line", group="open",
                     balls=rack["balls"], turn=0, groups=["open", "open"],
                     rack_seed=seed, shot_index=0,
                     origin="decision_v10_playable_varied_rack")
    if state["turn"] not in (0, 1) or len(state["groups"]) != 2:
        raise ValueError("Decision state lacks a valid turn or group pair")
    if state["group"] != state["groups"][state["turn"]]:
        raise ValueError("Decision actor group differs from the game state")
    if state["groups"] not in (["open", "open"], ["solids", "stripes"],
                               ["stripes", "solids"]):
        raise ValueError("Decision state has impossible group assignments")
    validate_task(state)
    state["state_sha256"] = state_fingerprint(state)
    return state


def load_pilot_state(task_id: int, split: str) -> dict:
    """Return one task from the frozen seed-diverse pilot, with pilot ID.

    Non-break rows are selected from distinct source racks. Every break uses
    a new playable varied rack keyed by pilot ID; source breaks only supply
    scenario membership. The returned ID is the manifest task ID, while
    ``source_id`` permits exact source-row auditing.
    """
    if type(task_id) is not int or not 0 <= task_id < pilot_count(split):
        raise ValueError(f"Decision pilot task outside {split} split")
    source_id = pilot_selection()[split][task_id]
    state = load_state(source_id, split)
    state["source_id"] = source_id
    state["id"] = task_id
    if state["scenario"] == "break":
        seed = BREAK_SEED_BASE[split] + task_id
        state["balls"] = make_varied_break(seed)["balls"]
        state["rack_seed"] = seed
    state["state_sha256"] = state_fingerprint(state)
    return state
