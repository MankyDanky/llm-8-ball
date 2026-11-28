"""Fresh development and sealed confirmation racks, paired across both seats."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import validate_task


KINDS = ("post", "break")
STAGES = ("dev", "confirm")
RACKS = {"dev": 5, "confirm": 200}  # Per opening kind.
BASE = {
    ("dev", "post"): 2_510_000_000,
    ("dev", "break"): 2_520_000_000,
    ("confirm", "post"): 2_610_000_000,
    ("confirm", "break"): 2_620_000_000,
}
FILES = {(stage, kind): Path(__file__).with_name(f"{stage}_{kind}.jsonl")
         for stage in STAGES for kind in KINDS}
FILE_SHA256 = {
    ("dev", "post"): "90e610e89464788d911111df0e0693b5c6af7f68798c16bdffed6b445c2850fc",
    ("dev", "break"): "0cbb62e6a35b451d11149e412440e9b09465fad60794488070fa44ba16052441",
    ("confirm", "post"): "1fd7e1a152c47fca6e5711c500a089bb620865d12d98fcec17f937eb213c378b",
    ("confirm", "break"): "99c556ba3bb149426ff14200c02b097ed2adabbd6608764b2c8ec5766cc4f99f",
}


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
        raise ValueError("Unknown gate stage")
    return [(kind, BASE[stage, kind] + i) for kind in KINDS
            for i in range(RACKS[stage])]


def game_identities(stage: str) -> list[tuple[str, int, str, int]]:
    """40 dev or 1,600 sealed tasks per checkpoint, with both opponents."""
    return [(kind, seed, opponent, seat)
            for kind, seed in identities(stage)
            for opponent in ("step49", "search24") for seat in (0, 1)]


def _make_opening(stage: str, kind: str, seed: int) -> dict:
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
        "stage": stage, "kind": kind, "split": "test",
        "opening": f"search_guided_promotion_v1_{stage}_{kind}",
        "state_sha256": state_hash(row["balls"]),
        "geometry_sha256": geometry_hash(row["balls"]),
    }


def write_openings() -> None:
    """Materialize once locally. Cloud workers only read immutable JSONL."""
    for stage in STAGES:
        for kind in KINDS:
            path = FILES[stage, kind]
            if path.exists():
                continue
            temp = path.with_name(path.name + ".tmp")
            try:
                with temp.open("w") as handle:
                    for _, seed in (item for item in identities(stage)
                                    if item[0] == kind):
                        handle.write(json.dumps(_make_opening(stage, kind, seed),
                                                separators=(",", ":")) + "\n")
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    verify_openings.cache_clear()


@lru_cache(maxsize=1)
def verify_openings() -> dict[tuple[str, str, int], dict]:
    if set(FILE_SHA256) != set(FILES):
        raise RuntimeError("Gate opening hashes have not been frozen")
    seen_states: set[str] = set()
    seen_geometries: set[str] = set()
    result: dict[tuple[str, str, int], dict] = {}
    for stage in STAGES:
        for kind in KINDS:
            path = FILES[stage, kind]
            if hashlib.sha256(path.read_bytes()).hexdigest() != FILE_SHA256[stage, kind]:
                raise ValueError(f"Frozen {stage}/{kind} opening file changed")
            rows = [json.loads(line) for line in path.read_text().splitlines()
                    if line.strip()]
            seeds = [BASE[stage, kind] + i for i in range(RACKS[stage])]
            if len(rows) != len(seeds) or [row.get("seed") for row in rows] != seeds:
                raise ValueError(f"{stage}/{kind} lacks ordered seeds")
            for row in rows:
                balls = row.get("balls")
                if (not isinstance(balls, list) or row.get("stage") != stage or
                        row.get("kind") != kind or row.get("split") != "test" or
                        row.get("opening") !=
                        f"search_guided_promotion_v1_{stage}_{kind}" or
                        row.get("state_sha256") != state_hash(balls) or
                        row.get("geometry_sha256") != geometry_hash(balls)):
                    raise ValueError("Opening identity, state, or geometry changed")
                state, geometry = row["state_sha256"], row["geometry_sha256"]
                if state in seen_states or geometry in seen_geometries:
                    raise ValueError("Duplicate physical opening in gate")
                seen_states.add(state)
                seen_geometries.add(geometry)
                validate_task({"phase": "regular" if kind == "post" else "break",
                               "placement": "none" if kind == "post" else "behind_line",
                               "group": "open", "balls": balls})
                if kind == "post":
                    if "cue" in row.get("break_pocketed", []) or \
                            "8" in row.get("break_pocketed", []):
                        raise ValueError("Post-break opening had scratch or 8 on break")
                    ids = {ball["id"] for ball in balls}
                    if (len(ids & {str(i) for i in range(1, 8)}) < 5 or
                            len(ids & {str(i) for i in range(9, 16)}) < 5):
                        raise ValueError("Post-break opening lacks group balls")
                elif len(balls) != 16 or not isinstance(row.get("rack_parameters"), dict):
                    raise ValueError("Varied-break opening is incomplete")
                result[stage, kind, row["seed"]] = row
    return result


def audit_prior_openings() -> int:
    """Reject overlap with all committed pool train/test opening datasets."""
    root = Path(__file__).resolve().parents[1]
    new = verify_openings()
    seeds = {seed for _, _, seed in new}
    states = {row["state_sha256"] for row in new.values()}
    geometries = {row["geometry_sha256"] for row in new.values()}
    checked = 0
    for path in root.rglob("*.jsonl"):
        if path in FILES.values() or path.name not in {
                "openings.jsonl", "snapshots.jsonl", "tasks.jsonl",
                "post_break.jsonl", "varied_break.jsonl"}:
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
                raise ValueError(f"Gate opening overlaps {path}: {row.get('seed')}")
    if checked < 1000:
        raise ValueError("Prior overlap audit inspected too few physical states")
    return checked


def load_opening(stage: str, kind: str, seed: int) -> dict:
    try:
        return verify_openings()[stage, kind, seed]
    except KeyError as exc:
        raise ValueError("Opening is outside the frozen gate") from exc


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "verify"))
    args = parser.parse_args()
    if args.command == "generate":
        write_openings()
    openings = verify_openings()
    print({"racks": len(openings), "prior_states_checked": audit_prior_openings(),
           "files": {f"{stage}/{kind}": FILE_SHA256[stage, kind]
                     for stage in STAGES for kind in KINDS}})
