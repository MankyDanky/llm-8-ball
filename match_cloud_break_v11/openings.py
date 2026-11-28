"""Frozen paired, physically varied legal break racks for direct AI matches."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task
from play.rack import make_varied_break


SEED_BASE = 1_500_000_000
RACKS = 50
OPENING_KIND = "varied_break_direct_v11"
OPENINGS = Path(__file__).with_name("openings.jsonl")
OPENINGS_SHA256 = "42b7b84585f1945c31af4df62db87fe86d469cf9acad5fba7474922f558d4e6d"


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def make_rack(seed: int) -> dict:
    if type(seed) is not int or not SEED_BASE <= seed < SEED_BASE + RACKS:
        raise ValueError("Seed is outside the direct-match break rack holdout")
    rack = make_varied_break(seed)
    balls = rack["balls"]
    return {"seed": seed, "split": "test", "opening": OPENING_KIND,
            "state_sha256": state_hash(balls),
            "geometry_sha256": geometry_hash(balls),
            "rack_parameters": rack["rack_parameters"],
            "rack_ids": rack["rack_ids"], "balls": balls}


@lru_cache(maxsize=1)
def verify_openings(path: Path = OPENINGS) -> dict[int, dict]:
    if path == OPENINGS and hashlib.sha256(path.read_bytes()).hexdigest() != OPENINGS_SHA256:
        raise ValueError("Direct-match break racks differ from the pinned file")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = list(range(SEED_BASE, SEED_BASE + RACKS))
    if len(rows) != RACKS or [row.get("seed") for row in rows] != expected:
        raise ValueError("Direct-match set must contain 50 ordered fresh rack seeds")
    states: set[str] = set()
    geometries: set[str] = set()
    for row in rows:
        seed = row["seed"]
        if row != make_rack(seed):
            raise ValueError(f"Rack {seed} differs from make_varied_break")
        validate_task({"phase": "break", "placement": "behind_line",
                       "group": "open", "balls": row["balls"]})
        if row["state_sha256"] in states or row["geometry_sha256"] in geometries:
            raise ValueError(f"Repeated direct-match rack at seed {seed}")
        states.add(row["state_sha256"])
        geometries.add(row["geometry_sha256"])
    return {row["seed"]: row for row in rows}


def audit_prior_openings() -> None:
    """Reject seed, full-state, or physical-geometry overlap with other datasets."""
    root = Path(__file__).resolve().parents[1]
    new = verify_openings()
    seeds = set(new)
    states = {row["state_sha256"] for row in new.values()}
    geometries = {row["geometry_sha256"] for row in new.values()}
    for path in root.rglob("*.jsonl"):
        if (path == OPENINGS or path.name not in
                {"openings.jsonl", "snapshots.jsonl", "tasks.jsonl"}):
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            if (row.get("seed") in seeds or row.get("state_sha256") in states or
                    geometry_hash(balls) in geometries):
                raise ValueError(f"Direct-match rack overlaps {path} at {row.get('seed')}")


def load_opening(seed: int) -> dict:
    try:
        return verify_openings()[seed]
    except KeyError as exc:
        raise ValueError("Seed is outside the direct-match break holdout") from exc


def write_openings(path: Path = OPENINGS) -> dict[int, dict]:
    if path.exists():
        return verify_openings(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w") as handle:
            for seed in range(SEED_BASE, SEED_BASE + RACKS):
                handle.write(json.dumps(make_rack(seed), separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()
    return verify_openings(path)
