"""Twelve frozen unseen tables, paired in both seats for each policy arm."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from hybrid_checkpoint_gate_v13.openings import geometry_hash, state_hash
from physics_v2.engine import validate_task


HERE = Path(__file__).resolve().parent
PATH = HERE / "openings.jsonl"
SHA256 = "5e53180c5233ba93b7c2d4ba0198ba5485f703285eac3df9d654c991688d594b"
BASE = {"post": 3_750_000_000, "break": 3_760_000_000}
RACKS_PER_KIND = 6
KINDS = ("post", "break")
VERSION = "hybrid_external_match_v15"


def identities() -> tuple[tuple[str, int, int], ...]:
    return tuple((kind, BASE[kind] + offset, seat)
                 for kind in KINDS for offset in range(RACKS_PER_KIND)
                 for seat in (0, 1))


@lru_cache(maxsize=1)
def verify_openings() -> dict[tuple[str, int], dict]:
    if hashlib.sha256(PATH.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Independent external-match openings changed")
    rows = [json.loads(line) for line in PATH.read_text().splitlines() if line.strip()]
    expected = [(kind, BASE[kind] + offset)
                for kind in KINDS for offset in range(RACKS_PER_KIND)]
    if len(rows) != len(expected) or [
            (row.get("kind"), row.get("seed")) for row in rows] != expected:
        raise ValueError("Independent opening identities changed")
    seen_states, seen_geometries = set(), set()
    result = {}
    for row in rows:
        balls = row["balls"]
        state, geometry = state_hash(balls), geometry_hash(balls)
        if (row.get("stage") != "external-v15" or row.get("split") != "test" or
                row.get("opening") != VERSION or
                row.get("state_sha256") != state or
                row.get("geometry_sha256") != geometry or
                state in seen_states or geometry in seen_geometries):
            raise ValueError("Independent opening state or geometry changed")
        task = {"phase": "regular" if row["kind"] == "post" else "break",
                "placement": "none" if row["kind"] == "post" else "behind_line",
                "group": "open", "balls": balls}
        validate_task(task)
        seen_states.add(state)
        seen_geometries.add(geometry)
        result[row["kind"], row["seed"]] = row
    return result


def load_opening(kind: str, seed: int) -> dict:
    try:
        return verify_openings()[kind, seed]
    except KeyError as exc:
        raise ValueError("Opening is outside the independent comparison") from exc


def audit_prior_openings() -> int:
    """Reject reuse of a prior physical table, seed, or layout."""
    root = HERE.parent
    new = verify_openings()
    seeds = {row["seed"] for row in new.values()}
    states = {row["state_sha256"] for row in new.values()}
    geometries = {row["geometry_sha256"] for row in new.values()}
    inspected = 0
    for source in root.rglob("*.jsonl"):
        if source == PATH or any(part.startswith(".") for part in
                                 source.relative_to(root).parts):
            continue
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            inspected += 1
            if (row.get("seed") in seeds or row.get("rack_seed") in seeds or
                    row.get("state_sha256") in states or
                    state_hash(balls) in states or
                    geometry_hash(balls) in geometries):
                raise ValueError(f"External opening overlaps {source}")
    if inspected < 1000:
        raise ValueError("External opening overlap audit saw too few prior tables")
    return inspected
