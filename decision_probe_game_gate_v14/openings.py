"""Fresh, immutable development and confirmation racks for game-level promotion."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task
POST_BASE = 2_700_000_000
BREAK_BASE = 2_800_000_000
DEV_RACKS_PER_KIND = 5
CONFIRM_RACKS_PER_KIND = 30
RACKS_PER_KIND = DEV_RACKS_PER_KIND + CONFIRM_RACKS_PER_KIND
KINDS = ("post", "break")
FILES = {
    "post": Path(__file__).with_name("post_break.jsonl"),
    "break": Path(__file__).with_name("varied_break.jsonl"),
}
EXPECTED_SHA256 = {
    "post": "4485319152ef84d5d28cd54a62fb3f0ed823f8cdbbd2dd273de83727ef60e6d9",
    "break": "64cd7e10d57524ecdbac013d790e6a14825fb8b2adb39a0f06d35893a47c92c2",
}


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def identities(stage: str) -> list[tuple[str, int]]:
    if stage not in ("dev", "confirm"):
        raise ValueError("Stage must be dev or confirm")
    begin = 0 if stage == "dev" else DEV_RACKS_PER_KIND
    end = DEV_RACKS_PER_KIND if stage == "dev" else RACKS_PER_KIND
    return [(kind, base + offset)
            for kind, base in (("post", POST_BASE), ("break", BREAK_BASE))
            for offset in range(begin, end)]


def _make_post(seed: int) -> dict:
    from match_cloud_v4.snapshots import generate_snapshot

    row = generate_snapshot(seed)
    return row | {"kind": "post", "split": "test",
                  "opening": "two_probe_game_post_break_v14",
                  "geometry_sha256": geometry_hash(row["balls"])}


def _make_break(seed: int) -> dict:
    from play.rack import make_varied_break

    rack = make_varied_break(seed)
    balls = rack["balls"]
    return {"kind": "break", "seed": seed, "split": "test",
            "opening": "two_probe_game_varied_break_v14",
            "state_sha256": state_hash(balls),
            "geometry_sha256": geometry_hash(balls),
            "rack_parameters": rack["rack_parameters"],
            "rack_ids": rack["rack_ids"], "balls": balls}


def write_openings() -> None:
    """Generate once locally; cloud workers only verify the committed fixture."""
    for kind, base, maker in (("post", POST_BASE, _make_post),
                              ("break", BREAK_BASE, _make_break)):
        path = FILES[kind]
        if path.exists():
            continue
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("w") as handle:
                for offset in range(RACKS_PER_KIND):
                    handle.write(json.dumps(maker(base + offset),
                                            separators=(",", ":")) + "\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()


@lru_cache(maxsize=1)
def verify_openings() -> dict[tuple[str, int], dict]:
    result: dict[tuple[str, int], dict] = {}
    states: set[str] = set()
    geometries: set[str] = set()
    for kind, base in (("post", POST_BASE), ("break", BREAK_BASE)):
        path = FILES[kind]
        expected = EXPECTED_SHA256[kind]
        if not expected or not path.is_file():
            raise RuntimeError(f"Frozen {kind} opening file or SHA is missing")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen {kind} opening file changed")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != RACKS_PER_KIND or [row.get("seed") for row in rows] != [
                base + i for i in range(RACKS_PER_KIND)]:
            raise ValueError(f"Wrong ordered {kind} seeds")
        for row in rows:
            balls = row.get("balls")
            if (row.get("kind") != kind or row.get("split") != "test" or
                    row.get("opening") != f"two_probe_game_{'post_break' if kind == 'post' else 'varied_break'}_v14" or
                    not isinstance(balls, list) or
                    row.get("state_sha256") != state_hash(balls) or
                    row.get("geometry_sha256") != geometry_hash(balls)):
                raise ValueError(f"Corrupt {kind} opening {row.get('seed')}")
            if row["state_sha256"] in states or row["geometry_sha256"] in geometries:
                raise ValueError("Duplicate promotion opening")
            states.add(row["state_sha256"])
            geometries.add(row["geometry_sha256"])
            validate_task({"phase": "regular" if kind == "post" else "break",
                           "placement": "none" if kind == "post" else "behind_line",
                           "group": "open", "balls": balls})
            if kind == "post":
                if "cue" in row.get("break_pocketed", []) or "8" in row.get("break_pocketed", []):
                    raise ValueError("Invalid post-break source")
            elif len(balls) != 16 or not isinstance(row.get("rack_parameters"), dict):
                raise ValueError("Invalid varied-break rack")
            result[kind, row["seed"]] = row
    return result


def audit_prior_openings() -> int:
    """Reject seed, state, and geometry overlap with every pool fixture."""
    root = Path(__file__).resolve().parents[1]
    ours = verify_openings()
    seeds = {seed for _, seed in ours}
    states = {row["state_sha256"] for row in ours.values()}
    geometries = {row["geometry_sha256"] for row in ours.values()}
    count = 0
    for path in root.rglob("*.jsonl"):
        if path in FILES.values():
            continue
        if "_runtime" in str(path):
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            count += 1
            if (row.get("seed") in seeds or row.get("state_sha256") in states or
                    state_hash(balls) in states or geometry_hash(balls) in geometries):
                raise ValueError(f"Promotion opening overlaps {path} at {row.get('seed')}")
    if count < 1_000:
        raise ValueError("Prior dataset overlap audit inspected too few states")
    return count


def load_opening(kind: str, seed: int) -> dict:
    try:
        return verify_openings()[kind, seed]
    except KeyError as exc:
        raise ValueError("Opening is outside frozen promotion gate") from exc
