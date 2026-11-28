"""Frozen varied-break racks for direct v19 versus Claude/GPT matches.

Each rack is played twice, once with the v19 model in each seat.  Development
and confirmation use separate seeds and never regenerate during a cloud match.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task
from play.rack import make_varied_break


HERE = Path(__file__).resolve().parent
STAGES = ("dev", "confirm")
RACKS = {"dev": 4, "confirm": 25}
SEED_BASE = {"dev": 6_210_000_000, "confirm": 6_220_000_000}
OPENING_KIND = "v19_external_ai_varied_break"
EXPECTED_SHA256 = {
    "dev": "4ce23abe61f51b524672ed26ac2025231e847dc4480ca91d886f3b7536fed06a",
    "confirm": "1072b76d79d9b7de54d31e2fdf8d905f1e72402d5925a2c788f40e839e82944f",
}


def path(stage: str) -> Path:
    if stage not in STAGES:
        raise ValueError("Unknown external match stage")
    return HERE / f"openings_{stage}.jsonl"


def identities(stage: str) -> list[int]:
    if stage not in STAGES:
        raise ValueError("Unknown external match stage")
    return [SEED_BASE[stage] + index for index in range(RACKS[stage])]


def game_identities(stage: str) -> list[tuple[int, int]]:
    """The same physical rack is assigned to both seats."""
    return [(seed, seat) for seed in identities(stage) for seat in (0, 1)]


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((ball["x"], ball["y"]) for ball in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def make_rack(stage: str, seed: int) -> dict:
    if seed not in identities(stage):
        raise ValueError("Seed is outside the frozen external match cohort")
    rack = make_varied_break(seed)
    balls = rack["balls"]
    return {
        "seed": seed, "stage": stage, "split": "test",
        "opening": OPENING_KIND,
        "state_sha256": state_hash(balls),
        "geometry_sha256": geometry_hash(balls),
        "rack_parameters": rack["rack_parameters"],
        "rack_ids": rack["rack_ids"],
        "balls": balls,
    }


def write_openings(stage: str) -> str:
    """Write the offline fixture once; refuse to overwrite existing bytes."""
    target = path(stage)
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if EXPECTED_SHA256[stage] and digest != EXPECTED_SHA256[stage]:
            raise ValueError(f"{stage} openings differ from pinned bytes")
        return digest
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w") as handle:
            for seed in identities(stage):
                handle.write(json.dumps(make_rack(stage, seed),
                                        separators=(",", ":")) + "\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(target.read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def verify_openings(stage: str) -> dict[int, dict]:
    target = path(stage)
    expected = EXPECTED_SHA256[stage]
    if not expected or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{stage} external match openings differ from pinned bytes")
    rows = [json.loads(line) for line in target.read_text().splitlines()
            if line.strip()]
    if len(rows) != RACKS[stage] or [row.get("seed") for row in rows] != identities(stage):
        raise ValueError("External match cohort has changed rack identities")
    seen_states: set[str] = set()
    seen_geometry: set[str] = set()
    for row in rows:
        seed = row["seed"]
        if row != make_rack(stage, seed):
            raise ValueError(f"External match rack {seed} was changed")
        validate_task({"phase": "break", "placement": "behind_line",
                       "group": "open", "balls": row["balls"]})
        state, geometry = row["state_sha256"], row["geometry_sha256"]
        if state in seen_states or geometry in seen_geometry:
            raise ValueError(f"External match rack {seed} repeats a prior rack")
        seen_states.add(state)
        seen_geometry.add(geometry)
    return {row["seed"]: row for row in rows}


def _seeds_in(value: object):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"seed", "rack_seed"} and type(item) is int:
                yield item
            elif key in {"seeds", "rack_seeds"} and isinstance(item, list):
                yield from (seed for seed in item if type(seed) is int)
            elif isinstance(item, (dict, list)):
                yield from _seeds_in(item)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                yield from _seeds_in(item)


def audit_prior_openings() -> dict[str, int]:
    """Reject overlap with prior physical tables and seed-only match records."""
    root = HERE.parent
    new = {stage: verify_openings(stage) for stage in STAGES}
    seeds = {seed for stage in STAGES for seed in new[stage]}
    states = {row["state_sha256"] for stage in STAGES
              for row in new[stage].values()}
    geometries = {row["geometry_sha256"] for stage in STAGES
                  for row in new[stage].values()}
    if len(seeds) != sum(map(len, new.values())) or len(states) != len(seeds) or \
            len(geometries) != len(seeds):
        raise ValueError("Development and confirmation cohorts overlap")
    checked = {"jsonl_rows": 0, "physical_tables": 0, "json_files": 0}
    for source in root.rglob("*.jsonl"):
        if HERE in source.parents or any(part.startswith(".") for part in
                                         source.relative_to(root).parts):
            continue
        with source.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                checked["jsonl_rows"] += 1
                prior = seeds.intersection(_seeds_in(row))
                if prior:
                    raise ValueError(f"External match seed overlaps {source}: {sorted(prior)}")
                balls = row.get("balls") if isinstance(row, dict) else None
                if isinstance(balls, list):
                    checked["physical_tables"] += 1
                    if (row.get("state_sha256") in states or
                            state_hash(balls) in states or
                            geometry_hash(balls) in geometries):
                        raise ValueError(f"External match table overlaps {source}")
    for source in root.rglob("*.json"):
        if HERE in source.parents or any(part.startswith(".") for part in
                                         source.relative_to(root).parts):
            continue
        checked["json_files"] += 1
        prior = seeds.intersection(_seeds_in(json.loads(source.read_text())))
        if prior:
            raise ValueError(f"External match seed overlaps {source}: {sorted(prior)}")
    if checked["physical_tables"] < 1_000:
        raise ValueError("Too few prior physical tables inspected")
    return checked


def load_opening(stage: str, seed: int) -> dict:
    try:
        return verify_openings(stage)[seed]
    except KeyError as exc:
        raise ValueError("Seed is outside the frozen external match cohort") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "verify"))
    args = parser.parse_args()
    if args.command == "generate":
        for stage in STAGES:
            print(stage, write_openings(stage))
    else:
        print("racks", {stage: len(verify_openings(stage)) for stage in STAGES},
              "paired_games", {stage: len(game_identities(stage)) for stage in STAGES},
              "prior", audit_prior_openings())
