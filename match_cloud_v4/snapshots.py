"""Build and verify fixed, physically simulated post-break match openings.

The 8-ball stays at the same location in every tight rack. Starting a match at
the break let a repeatable 8-on-break shot decide every Qwen-first game. These
openings retain the same pool physics and rules but start after distinct legal
breaks, so both models must play regular 8-ball from each paired state.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

from pooltool.constants import pocketed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "physics_v2"))
from engine import Action, TABLE, score, simulate, validate_task, valid_cue_position  # noqa: E402
from generate import make_break  # noqa: E402


SNAPSHOTS = Path(__file__).with_name("snapshots.jsonl")
SEED_COUNT = 50
MAX_ATTEMPTS = 100


def state_hash(balls: list[dict]) -> str:
    canonical = json.dumps(sorted(balls, key=lambda ball: ball["id"]),
                           sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def generate_snapshot(seed: int) -> dict:
    """Take the first legal, non-scratched, non-8 post-break state for a seed."""
    rack = make_break(seed, random.Random(8_204_600 + seed))
    rng = random.Random(8_205_600 + seed)
    for attempt in range(MAX_ATTEMPTS):
        cue_x = rng.uniform(TABLE.w * 0.30, TABLE.w * 0.70)
        cue_y = rng.uniform(TABLE.l * 0.16, TABLE.l * 0.23)
        if not valid_cue_position(rack, cue_x, cue_y):
            continue
        to_apex = math.degrees(math.atan2(TABLE.l * 0.68 - cue_y,
                                         TABLE.w / 2 - cue_x))
        action = Action(to_apex + rng.uniform(-5.0, 5.0),
                        rng.uniform(0.75, 1.0), 0.0, 0.0, 0.0, cue_x, cue_y)
        system = simulate(rack, action)
        _, details = score(rack, action, system)
        if details["foul"] or "8" in details["pocketed"] or "cue" in details["pocketed"]:
            continue
        balls = [
            {"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
             "y": round(float(ball.state.rvw[0][1]), 5)}
            for name, ball in system.balls.items() if ball.state.s != pocketed
        ]
        balls.sort(key=lambda ball: (ball["id"] != "cue",
                                     int(ball["id"]) if ball["id"] != "cue" else 0))
        state = {"phase": "regular", "placement": "none", "group": "open", "balls": balls}
        try:
            validate_task(state)
        except ValueError:
            continue
        if sum(ball["id"] in {str(i) for i in range(1, 8)} for ball in balls) < 5:
            continue
        if sum(ball["id"] in {str(i) for i in range(9, 16)} for ball in balls) < 5:
            continue
        return {
            "seed": seed,
            "opening": "neutral_post_break_v4",
            "state_sha256": state_hash(balls),
            "break_attempt": attempt,
            "break_action": {key: value for key, value in action.__dict__.items()
                             if value is not None},
            "break_pocketed": details["pocketed"],
            "balls": balls,
        }
    raise RuntimeError(f"No suitable legal post-break snapshot for seed {seed}")


def verify_snapshots(path: Path = SNAPSHOTS) -> list[dict]:
    snapshots = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(snapshots) != SEED_COUNT or [item["seed"] for item in snapshots] != list(range(SEED_COUNT)):
        raise ValueError("Snapshot file must contain exactly seeds 0..49 in order")
    seen = set()
    for item in snapshots:
        if item["opening"] != "neutral_post_break_v4":
            raise ValueError(f"Wrong snapshot opening for seed {item['seed']}")
        balls = item["balls"]
        validate_task({"phase": "regular", "placement": "none", "group": "open", "balls": balls})
        if item["state_sha256"] != state_hash(balls):
            raise ValueError(f"Snapshot hash mismatch for seed {item['seed']}")
        if item["state_sha256"] in seen:
            raise ValueError(f"Repeated post-break state for seed {item['seed']}")
        seen.add(item["state_sha256"])
        if "8" in item["break_pocketed"] or "cue" in item["break_pocketed"]:
            raise ValueError(f"Seed {item['seed']} did not survive the break")
        if len([ball for ball in balls if ball["id"] in {str(i) for i in range(1, 8)}]) < 5:
            raise ValueError(f"Seed {item['seed']} lacks enough solids")
        if len([ball for ball in balls if ball["id"] in {str(i) for i in range(9, 16)}]) < 5:
            raise ValueError(f"Seed {item['seed']} lacks enough stripes")
    return snapshots


def write_snapshots(path: Path = SNAPSHOTS) -> list[dict]:
    if path.exists():
        return verify_snapshots(path)
    snapshots = [generate_snapshot(seed) for seed in range(SEED_COUNT)]
    path.write_text("".join(json.dumps(item, separators=(",", ":")) + "\n"
                            for item in snapshots))
    return verify_snapshots(path)


if __name__ == "__main__":
    rows = write_snapshots()
    print(f"Verified {len(rows)} distinct legal post-break snapshots in {SNAPSHOTS}")
