"""Materialize a larger training split while retaining the v3 held-out split.

The state generator is the unchanged v3 game-history generator. Existing v3
states are copied byte-for-byte. New train states continue its disjoint even
rack-seed namespace; the 300 test states remain the exact v3 records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

from physics_v3.tasks import TASKS_PATH as V3_TASKS_PATH, make_task as v3_make_task


TASKS_PATH = Path(__file__).with_name("tasks.jsonl")
INDEX_PATH = Path(__file__).with_name("tasks.index.json")
DEFAULT_TRAIN_COUNT = 12_000
DEFAULT_TEST_COUNT = 300
V3_TRAIN_COUNT = 2_400


def _v3_rows(source: Path, test_count: int) -> tuple[list[bytes], list[bytes]]:
    train: list[bytes] = []
    test: list[bytes] = []
    for line in source.open("rb"):
        row = json.loads(line)
        split, index = row["split"], row["id"]
        if split == "train" and index < V3_TRAIN_COUNT:
            if index != len(train):
                raise ValueError(f"v3 train IDs are not consecutive at {index}")
            train.append(line)
        elif split == "test" and index < test_count:
            if index != len(test):
                raise ValueError(f"v3 test IDs are not consecutive at {index}")
            test.append(line)
    if len(train) != V3_TRAIN_COUNT or len(test) != test_count:
        raise ValueError("v3 source must contain all 2,400 train and requested test records")
    return train, test


def write_tasks(path: str | Path = TASKS_PATH, *, train_count: int = DEFAULT_TRAIN_COUNT,
                test_count: int = DEFAULT_TEST_COUNT,
                source: str | Path = V3_TASKS_PATH) -> dict:
    """Write JSONL and byte offsets atomically; return a reproducibility summary."""
    if train_count < V3_TRAIN_COUNT or test_count != DEFAULT_TEST_COUNT:
        raise ValueError("v4 requires >=2,400 train states and exactly 300 v3 test states")
    path = Path(path)
    source = Path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    train, test = _v3_rows(source, test_count)
    temp_path = path.with_name(path.name + ".tmp")
    index_path = path.with_name("tasks.index.json")
    index_temp = index_path.with_name(index_path.name + ".tmp")
    offsets: dict[str, list[int]] = {"train": [], "test": []}
    started = time.monotonic()
    try:
        with temp_path.open("wb") as handle:
            for line in train:
                offsets["train"].append(handle.tell())
                handle.write(line)
            for index in range(V3_TRAIN_COUNT, train_count):
                state = v3_make_task(index, "train")
                line = (json.dumps(state, separators=(",", ":")) + "\n").encode()
                offsets["train"].append(handle.tell())
                handle.write(line)
                if (index + 1) % 1_200 == 0:
                    print(f"Generated {index + 1}/{train_count} train states in "
                          f"{time.monotonic() - started:.1f}s", flush=True)
            for line in test:
                offsets["test"].append(handle.tell())
                handle.write(line)
        index_temp.write_text(json.dumps(offsets, separators=(",", ":")) + "\n")
        os.replace(temp_path, path)
        os.replace(index_temp, index_path)
    finally:
        temp_path.unlink(missing_ok=True)
        index_temp.unlink(missing_ok=True)
    summary = {
        "train_count": train_count, "test_count": test_count,
        "v3_test_sha256": hashlib.sha256(b"".join(test)).hexdigest(),
        "tasks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tasks_bytes": path.stat().st_size,
        "index_bytes": index_path.stat().st_size,
        "generation_seconds": round(time.monotonic() - started, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@lru_cache(maxsize=8)
def _offsets(path: Path) -> dict[str, list[int]]:
    return json.loads(path.with_name("tasks.index.json").read_text())


def load_task(index: int, split: str, path: str | Path = TASKS_PATH) -> dict:
    """Seek straight to a state, avoiding a scan of the 12,300-row file."""
    path = Path(path)
    offsets = _offsets(path)
    if split not in offsets or index < 0 or index >= len(offsets[split]):
        raise KeyError((split, index))
    with path.open("rb") as handle:
        handle.seek(offsets[split][index])
        row = json.loads(handle.readline())
    if row["split"] != split or row["id"] != index:
        raise ValueError(f"Corrupt task index for {split}:{index}")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generate", nargs="?")
    parser.add_argument("--train-count", type=int, default=DEFAULT_TRAIN_COUNT)
    parser.add_argument("--test-count", type=int, default=DEFAULT_TEST_COUNT)
    args = parser.parse_args()
    write_tasks(train_count=args.train_count, test_count=args.test_count)
