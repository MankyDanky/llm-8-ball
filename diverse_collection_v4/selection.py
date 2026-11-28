"""Pin v1 post-break source identities without exposing witness actions."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from diverse_collection_v1.dataset import MANIFEST_PATH, TASKS_PATH, load_state, sha256


SELECTION_PATH = Path(__file__).with_name("selection.json")
SCENARIOS = ("safety", "position")
COUNTS = {"train": 12, "test": 4}


@lru_cache(maxsize=1)
def _selection() -> dict:
    selected = json.loads(SELECTION_PATH.read_text())
    source = json.loads(MANIFEST_PATH.read_text())
    if selected.get("version") != "diverse-collection-v4-postbreak" or \
            selected.get("source_tasks_sha256") != source.get("tasks_sha256") or \
            sha256(TASKS_PATH) != selected["source_tasks_sha256"]:
        raise ValueError("V4 selection differs from the frozen v1 source")
    if set(selected.get("splits", {})) != set(COUNTS):
        raise ValueError("V4 selection has an unexpected split")
    for split, pairs in COUNTS.items():
        rows = selected["splits"][split]
        if len(rows) != 2 * pairs:
            raise ValueError(f"Wrong number of {split} post-break states")
        expected_ids = [3 * cycle + offset for cycle in range(pairs)
                        for offset in (1, 2)]
        if [row.get("source_task_id") for row in rows] != expected_ids:
            raise ValueError(f"{split} source IDs are not the frozen post-break cycles")
        for index, row in enumerate(rows):
            if (set(row) != {"source_task_id", "scenario", "state_sha256"} or
                    row["scenario"] != SCENARIOS[index % 2] or
                    row["state_sha256"] !=
                    source["selected_state_sha256"][split][row["source_task_id"]]):
                raise ValueError(f"{split} selection identity mismatch at {index}")
    return selected


def selected_ids(split: str) -> tuple[int, ...]:
    if split not in COUNTS:
        raise ValueError("Unknown split")
    return tuple(row["source_task_id"] for row in _selection()["splits"][split])


def selected_state(task_id: int, split: str) -> dict:
    """Return the original v1 row after checking its ID, split, and hash."""
    if type(task_id) is not int or task_id not in selected_ids(split):
        raise ValueError("Task is not in the frozen v4 post-break selection")
    row = next(row for row in _selection()["splits"][split]
               if row["source_task_id"] == task_id)
    state = load_state(task_id, split)
    if (state["id"] != task_id or state["split"] != split or
            state["scenario"] != row["scenario"] or
            state["state_sha256"] != row["state_sha256"] or
            state["phase"] != "regular" or state["placement"] != "none" or
            state["group"] not in {"solids", "stripes"}):
        raise ValueError("V4 source row no longer matches frozen post-break state")
    return state
