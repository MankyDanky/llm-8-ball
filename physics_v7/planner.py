"""Advisory direct-pot geometry with valid ball-in-hand cue locations.

The hints describe useful starting shots; they are not an action menu. A policy
can still choose any physical angle, power, spin, elevation, cue placement, or
called shot accepted by the game. Clear lanes only mean no *stationary ball*
blocks the straight paths; cushions, throw, spin, and pocket jaws still require
simulation.
"""

from __future__ import annotations

import math

from physics_v2.engine import RADIUS, TABLE, legal_targets, valid_cue_position


def _blockers(start: tuple[float, float], end: tuple[float, float],
              balls: list[dict], excluded: set[str]) -> list[str]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-12:
        return [ball["id"] for ball in balls if ball["id"] not in excluded]
    blocked = []
    for ball in balls:
        if ball["id"] in excluded:
            continue
        x, y = ball["x"] - start[0], ball["y"] - start[1]
        progress = (x * dx + y * dy) / length_sq
        if 0 < progress < 1:
            miss_sq = (x - progress * dx) ** 2 + (y - progress * dy) ** 2
            if miss_sq < (2 * RADIUS) ** 2:
                blocked.append(ball["id"])
    return sorted(blocked, key=lambda name: (name != "cue", int(name) if name != "cue" else 0))


def _cue_for_shot(task: dict, ghost: tuple[float, float],
                  pocket_direction: tuple[float, float],
                  original: tuple[float, float]) -> tuple[float, float] | None:
    if task["placement"] == "none":
        return original
    # Ball in hand is free and continuous. These are only sample straight-in
    # placements, searched from near to farther behind the ghost contact point.
    # Check the coordinates after display rounding: they are also the numbers
    # the model can copy into its action.
    for distance in (0.22, 0.30, 0.40, 0.52, 0.68):
        x = round(ghost[0] - pocket_direction[0] * distance, 6)
        y = round(ghost[1] - pocket_direction[1] * distance, 6)
        if valid_cue_position(task, x, y):
            return x, y
    # A currently placed cue is a useful fallback only when it is legal for
    # the new action. Some generated ball-in-hand states list the scratched
    # cue's old location, which cannot be replayed as a placement.
    fallback = round(original[0], 6), round(original[1], 6)
    return fallback if valid_cue_position(task, *fallback) else None


def build_hints(task: dict, limit: int = 12) -> list[dict]:
    """Rank direct-pot geometry while leaving the policy's actions unrestricted.

    Every legal ball/pocket pair is considered before returning up to ``limit``
    hints. Breaks have no called shot, so they return no direct-pot hints.
    Every ball-in-hand hint includes a legal ``cue_x``/``cue_y`` placement.
    """
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if task["phase"] == "break" or limit == 0:
        return []

    balls = task["balls"]
    cue_ball = next(ball for ball in balls if ball["id"] == "cue")
    original_cue = (cue_ball["x"], cue_ball["y"])
    hints = []
    for ball in balls:
        if ball["id"] not in legal_targets(task):
            continue
        object_position = (ball["x"], ball["y"])
        for pocket_id, pocket in TABLE.pockets.items():
            px, py = map(float, pocket.center[:2])
            object_distance = math.hypot(px - ball["x"], py - ball["y"])
            if object_distance < 1e-12:
                continue
            direction = ((px - ball["x"]) / object_distance,
                         (py - ball["y"]) / object_distance)
            ghost = (ball["x"] - 2 * RADIUS * direction[0],
                     ball["y"] - 2 * RADIUS * direction[1])
            ghost_reachable = bool(RADIUS < ghost[0] < TABLE.w - RADIUS and
                                   RADIUS < ghost[1] < TABLE.l - RADIUS)
            cue_position = _cue_for_shot(
                task, ghost, direction, original_cue)
            if cue_position is None:
                continue
            cue_dx, cue_dy = ghost[0] - cue_position[0], ghost[1] - cue_position[1]
            cue_distance = math.hypot(cue_dx, cue_dy)
            if cue_distance < 1e-12:
                continue
            aim = math.degrees(math.atan2(cue_dy, cue_dx)) % 360
            cosine = max(-1.0, min(1.0, (cue_dx * direction[0] +
                                       cue_dy * direction[1]) / cue_distance))
            cut = math.degrees(math.acos(cosine))
            # A relocated cue ball no longer blocks the object lane from its
            # stale task coordinates. Put it at the location used for aiming.
            placed_balls = [({**other, "x": cue_position[0], "y": cue_position[1]}
                             if other["id"] == "cue" else other) for other in balls]
            cue_blockers = _blockers(cue_position, ghost, placed_balls,
                                     {"cue", ball["id"]})
            object_blockers = _blockers(object_position, (px, py), placed_balls,
                                        {ball["id"]})
            hint = {
                "ball": ball["id"], "pocket": pocket_id,
                "ghost_angle_deg": round(aim, 2), "cut_deg": round(cut, 2),
                "cue_distance": round(cue_distance, 3),
                "object_distance": round(object_distance, 3),
                "cue_lane_clear": not cue_blockers,
                "object_lane_clear": not object_blockers,
                "ghost_reachable": ghost_reachable,
                "cue_blockers": cue_blockers,
                "object_blockers": object_blockers,
            }
            if task["placement"] != "none":
                hint["cue_x"], hint["cue_y"] = cue_position
            hints.append(hint)

    # Prioritize geometrically plausible pots; keep every ball/pocket eligible
    # for ranking. Ties are stable across machines and task file order.
    hints.sort(key=lambda hint: (
        not hint["ghost_reachable"],
        not (hint["cue_lane_clear"] and hint["object_lane_clear"]),
        not hint["object_lane_clear"], not hint["cue_lane_clear"],
        hint["cut_deg"], hint["object_distance"], hint["cue_distance"],
        int(hint["ball"]), hint["pocket"],
    ))
    return hints[:limit]
