"""Small, deterministic 8-ball shot-selection benchmark.

This is a strategy proxy. It estimates shot value from supplied candidate features;
it does not simulate ball motion or enforce a complete ruleset.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


TASKS = Path(__file__).with_name("tasks.jsonl")


def shot_value(task: dict, shot: dict) -> float:
    if shot["kind"] == "safety":
        return max(0.0, min(1.0, 0.10 + 0.40 * shot["safety_quality"] - 0.20 * shot["foul_risk"]))
    if shot["target"] != task["group"] and not (
        shot["target"] == "eight" and task["own_balls_left"] == 0
    ):
        return 0.0
    if shot["blocked"]:
        return 0.0
    p_make = max(
        0.02,
        min(0.97, 0.96 - 0.006 * shot["cut_degrees"]
            - 0.075 * shot["cue_distance"] - 0.055 * shot["pocket_distance"]),
    )
    scratch = shot["scratch_risk"]
    if shot["target"] == "eight":
        return p_make * (1 - scratch)
    return max(0.0, p_make * (0.65 + 0.35 * shot["position_quality"]) - 0.55 * scratch)


def grade(task: dict, answer: str) -> float:
    choice = answer.strip().upper()
    shots = {shot["id"]: shot for shot in task["shots"]}
    if choice not in shots:
        return 0.0
    values = {key: shot_value(task, shot) for key, shot in shots.items()}
    best = max(values.values())
    if best <= 0:
        return 0.0
    # Relative expected value gives useful partial credit for close choices.
    return round(values[choice] / best, 6)


def prompt(task: dict) -> str:
    lines = [
        "Choose the best 8-ball shot. Reply with exactly one shot ID (A, B, C, or D).",
        "Use these simplified estimates: a blocked pot is impossible; shooting the opponent's group",
        "or the 8 before your group is cleared is illegal. Prefer a high make chance, low scratch",
        "risk, and good cue-ball position. A safety can be better than a low-percentage pot.",
        f"Your group: {task['group']}; your balls remaining: {task['own_balls_left']}.",
        "Distances are in table-length units (smaller is easier).",
    ]
    for shot in task["shots"]:
        if shot["kind"] == "safety":
            lines.append(f"{shot['id']}: safety; safety quality {shot['safety_quality']:.2f}; foul risk {shot['foul_risk']:.2f}")
        else:
            lines.append(
                f"{shot['id']}: pot {shot['target']}; cut {shot['cut_degrees']} degrees; "
                f"cue distance {shot['cue_distance']:.1f}; pocket distance {shot['pocket_distance']:.1f}; "
                f"blocked {str(shot['blocked']).lower()}; scratch risk {shot['scratch_risk']:.2f}; "
                f"position quality {shot['position_quality']:.2f}"
            )
    return "\n".join(lines)


def make_task(index: int) -> dict:
    rng = random.Random(824_000 + index)
    group = rng.choice(["solids", "stripes"])
    remaining = rng.choice([0, 1, 2, 3, 4])
    other = "stripes" if group == "solids" else "solids"
    targets = (["eight", "eight", other] if remaining == 0 else
               [group, group, "eight" if index % 3 == 0 else other])
    shots = []
    for target in targets:
        shots.append({
            "kind": "pot", "target": target,
            "cut_degrees": rng.randrange(5, 76, 5),
            "cue_distance": round(rng.uniform(0.5, 4.0), 1),
            "pocket_distance": round(rng.uniform(0.5, 4.0), 1),
            "blocked": rng.random() < 0.16,
            "scratch_risk": round(rng.uniform(0.01, 0.38), 2),
            "position_quality": round(rng.uniform(0.1, 1.0), 2),
        })
    shots.append({"kind": "safety", "safety_quality": round(rng.uniform(0.1, 1.0), 2),
                  "foul_risk": round(rng.uniform(0.0, 0.25), 2)})
    rng.shuffle(shots)
    for label, shot in zip("ABCD", shots):
        shot["id"] = label
    return {"id": index, "group": group, "own_balls_left": remaining, "shots": shots}


def load_task(index: int) -> dict:
    with TASKS.open() as f:
        for line in f:
            task = json.loads(line)
            if task["id"] == index:
                return task
    raise KeyError(index)


if __name__ == "__main__":
    with TASKS.open("w") as f:
        for i in range(80):
            f.write(json.dumps(make_task(i), separators=(",", ":")) + "\n")
