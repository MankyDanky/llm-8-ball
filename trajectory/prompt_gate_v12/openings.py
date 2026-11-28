"""Frozen fresh post-break and varied-break openings for a paired prompt gate."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


POST_BASE = 3_110_000_000
BREAK_BASE = 3_120_000_000
RACKS_PER_KIND = 25
KINDS = ("post", "break")
OPENINGS = Path(__file__).with_name("openings.jsonl")
OPENINGS_SHA256 = "3eb2842ec9e61bf72baf7ec3519e852df139498bb1d0b2e546a55038edc0d32e"


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda row: row["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((row["x"], row["y"]) for row in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def identities() -> list[tuple[str, int]]:
    return [(kind, base + offset) for kind, base in
            (("post", POST_BASE), ("break", BREAK_BASE))
            for offset in range(RACKS_PER_KIND)]


def game_identities() -> list[tuple[str, int, int, str]]:
    return [(kind, seed, seat, variant)
            for kind, seed in identities() for seat in (0, 1)
            for variant in ("v4", "v12")]


def _generate(kind: str, seed: int) -> dict:
    if kind == "post":
        from match_cloud_v4.snapshots import generate_snapshot

        row = generate_snapshot(seed)
    else:
        from play.rack import make_varied_break

        rack = make_varied_break(seed)
        row = {"seed": seed, "balls": rack["balls"],
               "rack_ids": rack["rack_ids"],
               "rack_parameters": rack["rack_parameters"]}
    return row | {
        "kind": kind, "split": "test", "opening": f"prompt_gate_v12_{kind}",
        "state_sha256": state_hash(row["balls"]),
        "geometry_sha256": geometry_hash(row["balls"]),
    }


def write_openings(path: Path = OPENINGS) -> str:
    """Generate locally once; cloud workers only read the frozen JSONL."""
    if path.exists():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w") as handle:
            for kind, seed in identities():
                handle.write(json.dumps(_generate(kind, seed),
                                        separators=(",", ":")) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def verify_openings() -> dict[tuple[str, int], dict]:
    if not OPENINGS_SHA256 or hashlib.sha256(OPENINGS.read_bytes()).hexdigest() != OPENINGS_SHA256:
        raise ValueError("Prompt gate opening file is not frozen to its reviewed hash")
    rows = [json.loads(line) for line in OPENINGS.read_text().splitlines() if line.strip()]
    if len(rows) != 2 * RACKS_PER_KIND or \
            [(row.get("kind"), row.get("seed")) for row in rows] != identities():
        raise ValueError("Prompt gate opening identities changed")
    seen_states: set[str] = set()
    seen_geometry: set[str] = set()
    result = {}
    for row in rows:
        kind, seed, balls = row["kind"], row["seed"], row["balls"]
        state, geometry = state_hash(balls), geometry_hash(balls)
        if (row.get("split") != "test" or row.get("opening") != f"prompt_gate_v12_{kind}" or
                row.get("state_sha256") != state or row.get("geometry_sha256") != geometry or
                state in seen_states or geometry in seen_geometry):
            raise ValueError(f"Prompt gate opening changed or repeated at {kind}/{seed}")
        task = {"phase": "regular" if kind == "post" else "break",
                "placement": "none" if kind == "post" else "behind_line",
                "group": "open", "balls": balls}
        validate_task(task)
        if kind == "post":
            if ({"cue", "8"} & set(row.get("break_pocketed", [])) or
                    sum(ball["id"] in {str(i) for i in range(1, 8)} for ball in balls) < 5 or
                    sum(ball["id"] in {str(i) for i in range(9, 16)} for ball in balls) < 5):
                raise ValueError("Invalid post-break opening")
        elif len(balls) != 16 or not isinstance(row.get("rack_parameters"), dict):
            raise ValueError("Invalid varied-break opening")
        seen_states.add(state)
        seen_geometry.add(geometry)
        result[kind, seed] = row
    return result


def audit_prior_openings() -> int:
    """Reject the same physical starting state anywhere in prior local corpora."""
    root = Path(__file__).resolve().parents[1]
    new = verify_openings()
    seeds = {seed for _, seed in new}
    states = {row["state_sha256"] for row in new.values()}
    geometries = {row["geometry_sha256"] for row in new.values()}
    checked = 0
    for path in root.rglob("*.jsonl"):
        if path == OPENINGS:
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            checked += 1
            if (row.get("seed") in seeds or row.get("state_sha256") in states or
                    state_hash(balls) in states or geometry_hash(balls) in geometries):
                raise ValueError(f"Prompt gate overlaps {path} at seed {row.get('seed')}")
    if checked < 1_000:
        raise ValueError("Prompt gate overlap audit inspected too few prior states")
    return checked


def load_opening(kind: str, seed: int) -> dict:
    try:
        return verify_openings()[kind, seed]
    except KeyError as exc:
        raise ValueError("Opening is outside the frozen prompt gate") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "verify"))
    args = parser.parse_args()
    if args.command == "generate":
        print("opening_file_sha256", write_openings())
    else:
        print("racks", len(verify_openings()),
              "prior_rows_checked", audit_prior_openings())
