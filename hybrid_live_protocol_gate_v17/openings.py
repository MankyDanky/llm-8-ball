"""Fresh, frozen post-break and varied-break racks for the live-protocol gate."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


HERE = Path(__file__).resolve().parent
STAGES = ("dev", "confirm")
KINDS = ("post", "break")
RACKS_PER_KIND = {"dev": 4, "confirm": 50}
BASE = {
    ("dev", "post"): 4_110_000_000,
    ("dev", "break"): 4_120_000_000,
    ("confirm", "post"): 4_130_000_000,
    ("confirm", "break"): 4_140_000_000,
}
EXPECTED_SHA256 = {
    "dev": "0c2fd0a49c2e621e52bc8fe8a1d46b33e1e2c56f8ecdb5ebb3f4f2fbbc3a07cb",
    "confirm": "1ed5c16a3301901fdb09ceaec6c34fee1766f9c323e9bb8e4cc3a83e2ca2e307",
}


def path(stage: str) -> Path:
    if stage not in STAGES:
        raise ValueError("Unknown promotion stage")
    return HERE / f"openings_{stage}.jsonl"


def state_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted(balls, key=lambda row: row["id"]),
                        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def geometry_hash(balls: list[dict]) -> str:
    packed = json.dumps(sorted((row["x"], row["y"]) for row in balls),
                        separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def identities(stage: str) -> list[tuple[str, int]]:
    if stage not in STAGES:
        raise ValueError("Unknown promotion stage")
    return [(kind, BASE[stage, kind] + offset)
            for kind in KINDS for offset in range(RACKS_PER_KIND[stage])]


def game_identities(stage: str) -> list[tuple[str, int, int]]:
    return [(kind, seed, seat)
            for kind, seed in identities(stage) for seat in (0, 1)]


def _generate(stage: str, kind: str, seed: int) -> dict:
    if kind == "post":
        from match_cloud_v4.snapshots import generate_snapshot

        source = generate_snapshot(seed)
    else:
        from play.rack import make_varied_break

        rack = make_varied_break(seed)
        source = {"seed": seed, "balls": rack["balls"],
                  "rack_ids": rack["rack_ids"],
                  "rack_parameters": rack["rack_parameters"]}
    return source | {
        "stage": stage, "kind": kind, "split": "test",
        "opening": "hybrid_live_protocol_gate_v17",
        "state_sha256": state_hash(source["balls"]),
        "geometry_sha256": geometry_hash(source["balls"]),
    }


def write_openings(stage: str) -> str:
    """Generate local fixtures once; workers only read the frozen JSONL."""
    target = path(stage)
    if target.exists():
        return hashlib.sha256(target.read_bytes()).hexdigest()
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w") as handle:
            for kind, seed in identities(stage):
                handle.write(json.dumps(_generate(stage, kind, seed),
                                        separators=(",", ":")) + "\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(target.read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def verify_openings(stage: str) -> dict[tuple[str, int], dict]:
    target = path(stage)
    expected_hash = EXPECTED_SHA256[stage]
    if not expected_hash or hashlib.sha256(target.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"{stage} promotion openings differ from pinned bytes")
    rows = [json.loads(line) for line in target.read_text().splitlines() if line.strip()]
    if len(rows) != len(identities(stage)) or \
            [(row.get("kind"), row.get("seed")) for row in rows] != identities(stage):
        raise ValueError(f"{stage} promotion openings changed identity")
    seen_states: set[str] = set()
    seen_geometry: set[str] = set()
    result = {}
    for row in rows:
        kind, seed, balls = row["kind"], row["seed"], row["balls"]
        state, geometry = state_hash(balls), geometry_hash(balls)
        if (row.get("stage") != stage or row.get("split") != "test" or
                row.get("opening") != "hybrid_live_protocol_gate_v17" or
                row.get("state_sha256") != state or
                row.get("geometry_sha256") != geometry or
                state in seen_states or geometry in seen_geometry):
            raise ValueError(f"{stage} opening changed or repeated at {kind}/{seed}")
        task = {"phase": "regular" if kind == "post" else "break",
                "placement": "none" if kind == "post" else "behind_line",
                "group": "open", "balls": balls}
        validate_task(task)
        if kind == "post":
            present = {ball["id"] for ball in balls}
            if ({"cue", "8"} - present or
                    sum(str(i) in present for i in range(1, 8)) < 5 or
                    sum(str(i) in present for i in range(9, 16)) < 5):
                raise ValueError("Invalid post-break opening")
        elif len(balls) != 16 or not isinstance(row.get("rack_parameters"), dict):
            raise ValueError("Invalid varied-break opening")
        seen_states.add(state)
        seen_geometry.add(geometry)
        result[kind, seed] = row
    return result


def audit_prior_openings() -> int:
    """Check both cohorts against each other and all prior physical tables."""
    root = HERE.parent
    new = {stage: verify_openings(stage) for stage in STAGES}
    seeds = {seed for stage in STAGES for _, seed in new[stage]}
    states = {row["state_sha256"] for stage in STAGES
              for row in new[stage].values()}
    geometries = {row["geometry_sha256"] for stage in STAGES
                  for row in new[stage].values()}
    if (len(seeds) != sum(len(new[stage]) for stage in STAGES) or
            len(states) != len(seeds) or len(geometries) != len(seeds)):
        raise ValueError("Development and confirmation openings overlap")
    checked = 0
    own = {path(stage) for stage in STAGES}
    for source in root.rglob("*.jsonl"):
        if source in own or any(part.startswith(".") for part in source.relative_to(root).parts):
            continue
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            balls = row.get("balls")
            if not isinstance(balls, list):
                continue
            checked += 1
            if (row.get("seed") in seeds or row.get("rack_seed") in seeds or
                    row.get("state_sha256") in states or
                    state_hash(balls) in states or geometry_hash(balls) in geometries):
                raise ValueError(f"Promotion opening overlaps {source} at {row.get('seed')}")
    if checked < 1_000:
        raise ValueError("Promotion overlap audit inspected too few prior states")
    return checked


def load_opening(stage: str, kind: str, seed: int) -> dict:
    try:
        return verify_openings(stage)[kind, seed]
    except KeyError as exc:
        raise ValueError("Opening is outside the frozen promotion gate") from exc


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
              "prior_rows_checked", audit_prior_openings())
