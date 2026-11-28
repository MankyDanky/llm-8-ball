"""Frozen post-break openings for the independent decision-v11 game gate.

Generate once with ``python -m decision_game_gate_v13.openings generate``. The offline
generator is the same deterministic legal-break generator used for v4 matches;
cloud workers only read and verify the committed JSONL file.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


TEST_SEED_BASE = 2_100_000_000
TEST_OPENINGS = 400
# The existing v4 game loop imports both bases, but this evaluation-only spec has
# no training tasks. Keep its unused train namespace separate as well.
TRAIN_SEED_BASE = 2_110_000_000
TRAIN_OPENINGS = 0
OPENINGS = Path(__file__).with_name("openings.jsonl")
OPENINGS_SHA256 = "82e792bd356a6e02148c261cafedb45c867741aa72b58c67144cf408cf292fdf"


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
    if path == OPENINGS and hashlib.sha256(path.read_bytes()).hexdigest() != OPENINGS_SHA256:
        raise ValueError("Gate opening file differs from the frozen 400-rack dataset")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seeds = list(range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS))
    if len(rows) != TEST_OPENINGS or [row.get("seed") for row in rows] != seeds:
        raise ValueError("Gate cohort must contain exactly 400 ordered fresh seeds")
    seen_states: set[str] = set()
    seen_geometry: set[str] = set()
    result = {}
    for row in rows:
        seed, balls = row["seed"], row["balls"]
        if row.get("split") != "test" or row.get("opening") != "neutral_post_break_v4":
            raise ValueError(f"Invalid gate opening label at seed {seed}")
        validate_task({"phase": "regular", "placement": "none", "group": "open",
                       "balls": balls})
        state, geometry = state_hash(balls), geometry_hash(balls)
        if row.get("state_sha256") != state or state in seen_states or geometry in seen_geometry:
            raise ValueError(f"Corrupt or repeated gate opening at seed {seed}")
        if "8" in row["break_pocketed"] or "cue" in row["break_pocketed"]:
            raise ValueError(f"Invalid break outcome at seed {seed}")
        ids = {ball["id"] for ball in balls}
        if len(ids & {str(i) for i in range(1, 8)}) < 5 or \
                len(ids & {str(i) for i in range(9, 16)}) < 5:
            raise ValueError(f"Insufficient group balls at seed {seed}")
        seen_states.add(state)
        seen_geometry.add(geometry)
        result[seed] = row
    return result


def audit_prior_openings() -> None:
    """Reject overlap with every committed pool task/opening JSONL file."""
    root = Path(__file__).resolve().parents[1]
    new = verify_openings()
    new_seeds = set(new)
    new_states = {row["state_sha256"] for row in new.values()}
    new_geometry = {geometry_hash(row["balls"]) for row in new.values()}
    checked = 0
    for path in root.rglob("*.jsonl"):
        if path == OPENINGS or path.name not in {"openings.jsonl", "snapshots.jsonl", "tasks.jsonl"}:
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            checked += 1
            if (row.get("seed") in new_seeds or row.get("state_sha256") in new_states or
                    state_hash(balls) in new_states or geometry_hash(balls) in new_geometry):
                raise ValueError(f"Gate cohort overlaps {path} at seed {row.get('seed')}")
    if checked < 1000:
        raise ValueError("Prior opening/task audit inspected unexpectedly few states")


def load_opening(seed: int) -> dict:
    try:
        return verify_openings()[seed]
    except KeyError as exc:
        raise ValueError(f"Seed {seed} is outside the gate cohort") from exc


def write_openings(path: Path = OPENINGS) -> dict[int, dict]:
    """Materialize 400 deterministic break outcomes outside cloud workers."""
    if path.exists():
        rows = verify_openings(path)
        if path == OPENINGS:
            audit_prior_openings()
        return rows
    from match_cloud_v4.snapshots import generate_snapshot

    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w") as handle:
            for seed in range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS):
                row = generate_snapshot(seed) | {"split": "test"}
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()
    rows = verify_openings(path)
    if path == OPENINGS:
        audit_prior_openings()
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "verify"))
    args = parser.parse_args()
    rows = write_openings() if args.command == "generate" else verify_openings()
    audit_prior_openings()
    print(f"Verified {len(rows)} disjoint paired gate openings")
