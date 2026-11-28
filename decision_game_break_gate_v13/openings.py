"""Frozen, physically varied 8-ball break racks for a two-seat evaluation gate.

The 8 stays in the center of each tight triangle and the two back corners
contain one solid and one stripe. Rotation, translation, spacing, settling
jitter, and ball order are deterministic from a fresh evaluation-only seed.
The cue starts behind the head line; the acting player can reposition it.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import Action, TABLE, score, simulate
from pooltool.constants import pocketed
from play.rack import make_varied_break


TEST_SEED_BASE = 2_200_000_000
TEST_OPENINGS = 100
TRAIN_SEED_BASE = 2_210_000_000  # Imported by the v4 loop; no train tasks exist.
TRAIN_OPENINGS = 0
OPENINGS = Path(__file__).with_name("openings.jsonl")
OPENINGS_SHA256 = "f1e7e32f508b0d37e72648831ee98d37b203ec6479d552f4e90888d36dec8f6a"
OPENING_KIND = "varied_break_v13"
PROBE_ACTION = Action(90.0, 0.90, 0.0, 0.0, 0.0, TABLE.w / 2, TABLE.l * 0.19)


def state_hash(balls: list[dict]) -> str:
    canonical = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    canonical = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def make_rack(seed: int) -> dict:
    if not TEST_SEED_BASE <= seed < TEST_SEED_BASE + TEST_OPENINGS:
        raise ValueError("Seed is outside the evaluation-only varied-break gate")
    task = make_varied_break(seed)
    balls = task["balls"]
    return {"seed": seed, "split": "test", "opening": OPENING_KIND,
            "state_sha256": state_hash(balls), "geometry_sha256": geometry_hash(balls),
            "rack_parameters": task["rack_parameters"], "rack_ids": task["rack_ids"],
            "balls": balls}


def probe_break(row: dict) -> dict:
    state = {"phase": "break", "placement": "behind_line", "group": "open",
             "balls": row["balls"]}
    system = simulate(state, PROBE_ACTION)
    _, details = score(state, PROBE_ACTION, system)
    remaining = [{"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
                  "y": round(float(ball.state.rvw[0][1]), 5)}
                 for name, ball in system.balls.items() if ball.state.s != pocketed]
    return {"first_hit": details["first_hit"], "pocketed": details["pocketed"],
            "foul": bool(details["foul"]),
            "final_geometry_sha256": geometry_hash(remaining),
            "cue_final_x": next((ball["x"] for ball in remaining if ball["id"] == "cue"), None)}


@lru_cache(maxsize=1)
def verify_openings(path: Path = OPENINGS) -> dict[int, dict]:
    if path == OPENINGS and hashlib.sha256(path.read_bytes()).hexdigest() != OPENINGS_SHA256:
        raise ValueError("Varied-break file differs from the pinned evaluation dataset")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seeds = list(range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS))
    if len(rows) != TEST_OPENINGS or [row.get("seed") for row in rows] != seeds:
        raise ValueError("Varied-break gate needs exactly 100 ordered fresh seeds")
    states: set[str] = set()
    geometries: set[str] = set()
    result = {}
    for row in rows:
        seed, balls = row["seed"], row["balls"]
        if row.get("split") != "test" or row.get("opening") != OPENING_KIND:
            raise ValueError(f"Invalid varied-break label at {seed}")
        if row != make_rack(seed):
            raise ValueError(f"Varied-break rack does not match deterministic generator at {seed}")
        state, geometry = state_hash(balls), geometry_hash(balls)
        if (row.get("state_sha256") != state or row.get("geometry_sha256") != geometry
                or state in states or geometry in geometries):
            raise ValueError(f"Corrupt or repeated varied-break rack at {seed}")
        states.add(state)
        geometries.add(geometry)
        result[seed] = row
    return result


def audit_prior_openings() -> None:
    """Reject seed, state, or physical-geometry overlap with prior datasets."""
    root = Path(__file__).resolve().parents[1]
    new = verify_openings()
    seeds = set(new)
    states = {row["state_sha256"] for row in new.values()}
    geometries = {row["geometry_sha256"] for row in new.values()}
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
            if (row.get("seed") in seeds or row.get("state_sha256") in states or
                    state_hash(balls) in states or
                    geometry_hash(balls) in geometries):
                raise ValueError(f"Varied-break gate overlaps {path} at {row.get('seed')}")
    if checked < 1000:
        raise ValueError("Prior opening/task audit inspected unexpectedly few states")


def audit_probe_diversity() -> dict:
    rows = verify_openings()
    probes = {seed: probe_break(row) for seed, row in rows.items()}
    unique_final_geometry = len({probe["final_geometry_sha256"] for probe in probes.values()})
    outcome_patterns = len({(len(probe["pocketed"]), probe["foul"], probe["first_hit"])
                            for probe in probes.values()})
    cue_positions = [probe["cue_final_x"] for probe in probes.values()
                     if probe["cue_final_x"] is not None]
    if unique_final_geometry < 95 or outcome_patterns < 3 or (
            not cue_positions or max(cue_positions) - min(cue_positions) < 0.10):
        raise ValueError("Rack variation does not meaningfully change physical break outcomes")
    return {"racks": len(rows), "unique_final_geometries": unique_final_geometry,
            "outcome_patterns": outcome_patterns,
            "cue_final_x_range_m": round(max(cue_positions) - min(cue_positions), 5),
            "probe_pocket_counts": sorted({len(probe["pocketed"]) for probe in probes.values()}),
            "probe_foul_count": sum(probe["foul"] for probe in probes.values())}


def load_opening(seed: int) -> dict:
    try:
        return verify_openings()[seed]
    except KeyError as exc:
        raise ValueError("Seed is outside the varied-break holdout") from exc


def write_openings(path: Path = OPENINGS) -> dict[int, dict]:
    if path.exists():
        return verify_openings(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w") as handle:
            for seed in range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS):
                handle.write(json.dumps(make_rack(seed), separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    verify_openings.cache_clear()
    return verify_openings(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "verify", "probe"))
    args = parser.parse_args()
    if args.command == "generate":
        write_openings()
    elif args.command == "verify":
        verify_openings()
        audit_prior_openings()
    else:
        print(json.dumps(audit_probe_diversity(), indent=2))
    print(f"Verified {TEST_OPENINGS} evaluation-only varied break racks")
