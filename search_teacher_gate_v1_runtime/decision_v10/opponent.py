"""Small deterministic continuation policy evaluated on guarded physics.

This policy only supplies non-trainable follow-up actions. Its finite direct-pot
search limits the reward's meaning, while every learner action remains free.
"""

from __future__ import annotations

import json

from physics_v2.engine import TABLE
from physics_v3.planner import build_hints
from physics_v3.schema import parse_shot
from play.server import score as guarded_score
from physics_v8.guard import PhysicsStateError


class GuardedSearchOpponent:
    def __init__(self, max_simulations: int = 8):
        if max_simulations < 1:
            raise ValueError("Search simulation count must be positive")
        self.max_simulations = max_simulations

    def __call__(self, task: dict, observation: str = "") -> str:
        del observation
        if task["phase"] == "break":
            return json.dumps({
                "intent": "break", "angle_deg": 90.0, "power": 0.92,
                "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
                "cue_x": round(TABLE.w / 2, 5),
                "cue_y": round(TABLE.l * 0.19, 5),
            }, separators=(",", ":"))

        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        best: tuple[tuple[float, ...], dict] | None = None
        attempts = 0
        for hint in build_hints(task, limit=8):
            distance = hint["cue_distance"] + hint["object_distance"]
            base_power = max(0.28, min(0.78, 0.23 + 0.13 * distance))
            for power in (base_power, min(0.90, base_power + 0.17)):
                for offset in (0.0, -1.2, 1.2):
                    if attempts >= self.max_simulations:
                        break
                    payload = {
                        "intent": "pot",
                        "angle_deg": (hint["ghost_angle_deg"] + offset) % 360,
                        "power": power, "side_spin": 0.0, "top_spin": 0.0,
                        "elevation_deg": 0.0, "call_ball": hint["ball"],
                        "call_pocket": hint["pocket"],
                    }
                    if task["placement"] != "none":
                        payload.update(cue_x=hint.get("cue_x", cue["x"]),
                                       cue_y=hint.get("cue_y", cue["y"]))
                    try:
                        shot = parse_shot(json.dumps(payload), task)
                    except ValueError:
                        if task["placement"] == "none":
                            continue
                        payload.update(cue_x=cue["x"], cue_y=cue["y"])
                        try:
                            shot = parse_shot(json.dumps(payload), task)
                        except ValueError:
                            continue
                    try:
                        _, details = guarded_score(task, shot.action)
                    except PhysicsStateError:
                        # The same transition would fail the playable game's
                        # next-state validation. Try another physical shot.
                        continue
                    attempts += 1
                    rank = (float(not details["foul"]),
                            float(details["called_pot"]),
                            float(details["first_hit"] == hint["ball"]),
                            float(len(set(details["pocketed"]) - {"cue", "8"})),
                            -float(hint["cut_deg"]), -float(distance))
                    if best is None or rank > best[0]:
                        best = (rank, payload)
                    if details["called_pot"] and not details["foul"]:
                        return json.dumps(payload, separators=(",", ":"))
                if attempts >= self.max_simulations:
                    break
            if attempts >= self.max_simulations:
                break
        if best is None:
            raise RuntimeError("Fixed search found no legal candidate")
        return json.dumps(best[1], separators=(",", ":"))
