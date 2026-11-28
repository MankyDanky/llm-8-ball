"""Frozen, disjoint post-break and varied-break racks for the search teacher gate."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


POST_BASE = 2_300_000_000
BREAK_BASE = 2_400_000_000
RACKS_PER_KIND = 50
KINDS = ("post", "break")
POST_FILE = Path(__file__).with_name("post_break.jsonl")
BREAK_FILE = Path(__file__).with_name("varied_break.jsonl")
POST_SHA256 = "8156018eb4fa2375288902498a21622987c15476ebb630a6e5994ccbfe6d6f1f"
BREAK_SHA256 = "eb8c0d8395226943d388b56206bf3e85fab71e5daf2d0bba7bca062109c05fc8"


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def identities() -> list[tuple[str, int]]:
    return ([("post", POST_BASE + i) for i in range(RACKS_PER_KIND)] +
            [("break", BREAK_BASE + i) for i in range(RACKS_PER_KIND)])


def _make_post(seed: int) -> dict:
    from match_cloud_v4.snapshots import generate_snapshot

    row = generate_snapshot(seed)
    return row | {"kind": "post", "split": "test",
                  "opening": "search_teacher_post_break_v1",
                  "geometry_sha256": geometry_hash(row["balls"])}


def _make_break(seed: int) -> dict:
    from play.rack import make_varied_break

    rack = make_varied_break(seed)
    balls = rack["balls"]
    return {"kind": "break", "seed": seed, "split": "test",
            "opening": "search_teacher_varied_break_v1",
            "state_sha256": state_hash(balls),
            "geometry_sha256": geometry_hash(balls),
            "rack_parameters": rack["rack_parameters"],
            "rack_ids": rack["rack_ids"], "balls": balls}


def write_openings() -> None:
    """Materialize each cohort once; cloud workers only verify and read it."""
    for kind, path, base, maker in (
        ("post", POST_FILE, POST_BASE, _make_post),
        ("break", BREAK_FILE, BREAK_BASE, _make_break),
    ):
        if path.exists():
            continue
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("w") as handle:
                for offset in range(RACKS_PER_KIND):
                    row = maker(base + offset)
                    if row["kind"] != kind:
                        raise AssertionError("Opening generator returned the wrong kind")
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()


@lru_cache(maxsize=1)
def verify_openings() -> dict[tuple[str, int], dict]:
    result: dict[tuple[str, int], dict] = {}
    seen_states: set[str] = set()
    seen_geometries: set[str] = set()
    for kind, path, base, expected_digest in (
        ("post", POST_FILE, POST_BASE, POST_SHA256),
        ("break", BREAK_FILE, BREAK_BASE, BREAK_SHA256),
    ):
        if not path.is_file():
            raise RuntimeError(f"Frozen {kind} openings have not been generated")
        if expected_digest and hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"Frozen {kind} opening file changed")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != RACKS_PER_KIND or [row.get("seed") for row in rows] != [
                base + i for i in range(RACKS_PER_KIND)]:
            raise ValueError(f"{kind} cohort lacks its 50 ordered seeds")
        for row in rows:
            balls = row.get("balls")
            if (row.get("kind") != kind or row.get("split") != "test" or
                    row.get("opening") != f"search_teacher_{'post_break' if kind == 'post' else 'varied_break'}_v1" or
                    not isinstance(balls, list) or
                    row.get("state_sha256") != state_hash(balls) or
                    row.get("geometry_sha256") != geometry_hash(balls)):
                raise ValueError(f"Corrupt {kind} opening at seed {row.get('seed')}")
            state, geometry = row["state_sha256"], row["geometry_sha256"]
            if state in seen_states or geometry in seen_geometries:
                raise ValueError("Duplicate physical opening in teacher gate")
            seen_states.add(state)
            seen_geometries.add(geometry)
            validate_task({"phase": "regular" if kind == "post" else "break",
                           "placement": "none" if kind == "post" else "behind_line",
                           "group": "open", "balls": balls})
            if kind == "post":
                if "cue" in row.get("break_pocketed", []) or \
                        "8" in row.get("break_pocketed", []):
                    raise ValueError("Post-break rack had a scratch or 8 on break")
                if (sum(ball["id"] in {str(i) for i in range(1, 8)} for ball in balls) < 5 or
                        sum(ball["id"] in {str(i) for i in range(9, 16)} for ball in balls) < 5):
                    raise ValueError("Post-break rack is missing too many group balls")
            else:
                if len(balls) != 16 or not isinstance(row.get("rack_parameters"), dict):
                    raise ValueError("Varied break rack has incomplete geometry")
            result[kind, row["seed"]] = row
    return result


def audit_prior_openings() -> int:
    """Reject seed or exact table overlap with committed pool datasets."""
    root = Path(__file__).resolve().parents[1]
    ours = verify_openings()
    seeds = {seed for _, seed in ours}
    states = {row["state_sha256"] for row in ours.values()}
    geometries = {row["geometry_sha256"] for row in ours.values()}
    count = 0
    for path in root.rglob("*.jsonl"):
        if path in (POST_FILE, BREAK_FILE) or path.name not in {
                "openings.jsonl", "snapshots.jsonl", "tasks.jsonl"}:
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
                raise ValueError(f"Teacher gate opening overlaps {path} at {row.get('seed')}")
    if count < 1_000:
        raise ValueError("Prior dataset overlap audit inspected too few states")
    return count


def load_opening(kind: str, seed: int) -> dict:
    try:
        return verify_openings()[kind, seed]
    except KeyError as exc:
        raise ValueError("Opening identity is outside the frozen teacher gate") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "verify"))
    args = parser.parse_args()
    if args.command == "generate":
        write_openings()
    rows = verify_openings()
    print({"openings": len(rows), "prior_states_checked": audit_prior_openings(),
           "post_sha256": hashlib.sha256(POST_FILE.read_bytes()).hexdigest(),
           "break_sha256": hashlib.sha256(BREAK_FILE.read_bytes()).hexdigest()})
