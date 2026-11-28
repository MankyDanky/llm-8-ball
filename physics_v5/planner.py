"""Unobstructed advisory straight-line shots for the v5 prompt.

These hints never restrict the policy's continuous action or its called shot.
They omit impossible direct-cut geometry and make ball-in-hand placements
explicit, so a hint cannot silently assume the game's temporary cue position.
"""

from __future__ import annotations

import math

from physics_v2.engine import RADIUS, TABLE, legal_targets, valid_cue_position
from physics_v3.planner import _blockers


def _cue_position(task: dict, ghost: tuple[float, float],
                  direction: tuple[float, float],
                  current: tuple[float, float]) -> tuple[float, float] | None:
    if task["placement"] == "none":
        return current
    # A ball-in-hand hint must include an actual legal cue placement. The
    # current cue coordinates after a foul are just a legal starting location.
    for distance in (0.22, 0.30, 0.40, 0.52, 0.68):
        x = ghost[0] - direction[0] * distance
        y = ghost[1] - direction[1] * distance
        if valid_cue_position(task, x, y):
            return x, y
    return None


def build_hints(task: dict, limit: int = 6) -> list[dict]:
    """Rank unobstructed direct-contact geometry without restricting actions.

    A blocked cue or object lane is never shown as a direct-pot hint. Blocker
    checks use the cue position shown on that hint, including ball in hand.
    """
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if task["phase"] == "break" or limit == 0:
        return []

    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    current = cue["x"], cue["y"]
    hints = []
    for ball in task["balls"]:
        if ball["id"] not in legal_targets(task):
            continue
        for pocket_id, pocket in TABLE.pockets.items():
            px, py = map(float, pocket.center[:2])
            object_distance = math.hypot(px - ball["x"], py - ball["y"])
            if object_distance < 1e-12:
                continue
            direction = ((px - ball["x"]) / object_distance,
                         (py - ball["y"]) / object_distance)
            ghost = (ball["x"] - 2 * RADIUS * direction[0],
                     ball["y"] - 2 * RADIUS * direction[1])
            if not (RADIUS < ghost[0] < TABLE.w - RADIUS and
                    RADIUS < ghost[1] < TABLE.l - RADIUS):
                continue
            cue_position = _cue_position(task, ghost, direction, current)
            if cue_position is None:
                continue
            cue_dx = ghost[0] - cue_position[0]
            cue_dy = ghost[1] - cue_position[1]
            cue_distance = math.hypot(cue_dx, cue_dy)
            if cue_distance < 1e-12:
                continue
            cosine = max(-1.0, min(1.0, (cue_dx * direction[0] +
                                       cue_dy * direction[1]) / cue_distance))
            cut = math.degrees(math.acos(cosine))
            displayed_cut = round(cut, 2)
            if displayed_cut >= 90.0:
                # A straight cue-ball collision cannot send the object ball
                # to a pocket behind the incoming cue-ball direction.
                continue
            moved_balls = [({**other, "x": cue_position[0], "y": cue_position[1]}
                            if other["id"] == "cue" else other)
                           for other in task["balls"]]
            cue_blockers = _blockers(cue_position, ghost, moved_balls,
                                     {"cue", ball["id"]})
            object_blockers = _blockers((ball["x"], ball["y"]), (px, py),
                                        moved_balls, {ball["id"]})
            if cue_blockers or object_blockers:
                continue
            hint = {
                "ball": ball["id"], "pocket": pocket_id,
                "ghost_angle_deg": round(math.degrees(math.atan2(cue_dy, cue_dx)) % 360, 2),
                "cut_deg": displayed_cut,
                "cue_distance": round(cue_distance, 3),
                "object_distance": round(object_distance, 3),
                "cue_lane_clear": not cue_blockers,
                "object_lane_clear": not object_blockers,
                "cue_blockers": cue_blockers,
                "object_blockers": object_blockers,
            }
            if task["placement"] != "none":
                hint["cue_x"] = round(cue_position[0], 4)
                hint["cue_y"] = round(cue_position[1], 4)
            hints.append(hint)

    hints.sort(key=lambda hint: (hint["cut_deg"], hint["object_distance"],
                                 hint["cue_distance"], int(hint["ball"]),
                                 hint["pocket"]))
    return hints[:limit]
