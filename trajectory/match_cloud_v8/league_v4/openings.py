"""Frozen, varied post-break openings for full-game training.

Each opening is the outcome of a legal, neutral break under the same Pooltool
physics as the playable game. The learner and its frozen opponent alternate who
acts first on the same opening; train and test openings are disjoint.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


TRAIN_SEED_BASE = 780_000_000
TEST_SEED_BASE = 980_000_000
TRAIN_OPENINGS = 500
TEST_OPENINGS = 40
OPENINGS = Path(__file__).with_name("openings.jsonl")


def expected_seeds() -> dict[int, str]:
    return ({TRAIN_SEED_BASE + i: "train" for i in range(TRAIN_OPENINGS)} |
            {TEST_SEED_BASE + i: "test" for i in range(TEST_OPENINGS)})


def state_hash(balls: list[dict]) -> str:
    canonical = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    canonical = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=1)
def verify_openings(path: Path = OPENINGS) -> dict[int, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = expected_seeds()
    if len(rows) != len(expected) or {row["seed"] for row in rows} != set(expected):
        raise ValueError("Opening file needs exactly 500 train and 40 test seeds")
    seen_states: set[str] = set()
    seen_geometry: dict[str, str] = {}
    by_seed = {}
    for row in rows:
        seed = row["seed"]
        if row.get("split") != expected[seed] or row.get("opening") != "neutral_post_break_v4":
            raise ValueError(f"Wrong split or opening for seed {seed}")
        balls = row["balls"]
        validate_task({"phase": "regular", "placement": "none", "group": "open",
                       "balls": balls})
        if row["state_sha256"] != state_hash(balls):
            raise ValueError(f"Opening hash mismatch for seed {seed}")
        if row["state_sha256"] in seen_states:
            raise ValueError(f"Duplicate labeled opening for seed {seed}")
        seen_states.add(row["state_sha256"])
        geometry = geometry_hash(balls)
        if geometry in seen_geometry:
            raise ValueError(f"Duplicate physical opening at {seed} and {seen_geometry[geometry]}")
        seen_geometry[geometry] = str(seed)
        if "8" in row["break_pocketed"] or "cue" in row["break_pocketed"]:
            raise ValueError(f"Invalid post-break opening for seed {seed}")
        by_seed[seed] = row
    return by_seed


def load_opening(seed: int) -> dict:
    try:
        return verify_openings()[seed]
    except KeyError as exc:
        raise ValueError(f"No frozen opening for seed {seed}") from exc


def write_openings(path: Path = OPENINGS) -> dict[int, dict]:
    """Generate once locally; no game worker invokes this function."""
    if path.exists():
        return verify_openings(path)
    from match_cloud_v4.snapshots import generate_snapshot

    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w") as handle:
            for seed, split in expected_seeds().items():
                row = generate_snapshot(seed)
                row["split"] = split
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()
    return verify_openings(path)


if __name__ == "__main__":
    rows = write_openings()
    print(f"Verified {len(rows)} distinct post-break openings in {OPENINGS}")
