"""Deterministic legal 8-ball rack geometry shared by play and evaluation.

Each seed changes ball order, rack angle, apex position, row spacing, and small
settling offsets. The 8 is centered and the rear corners are opposite groups.
The result is a normal break task: the shooter retains full cue placement and
all shot controls, and the balls are simulated by the usual Pooltool engine.
"""

from __future__ import annotations

import math
import random

from physics_v2.engine import RADIUS, TABLE, validate_task


MIN_SEPARATION = 2 * RADIUS + 0.0003


def _rack_ids(rng: random.Random) -> dict[tuple[int, int], str]:
    solids = list(range(1, 8))
    stripes = list(range(9, 16))
    rng.shuffle(solids)
    rng.shuffle(stripes)
    back_left = str(solids.pop())
    back_right = str(stripes.pop())
    if rng.randrange(2):
        back_left, back_right = back_right, back_left
    other = [str(value) for value in solids + stripes]
    rng.shuffle(other)
    result = {(2, 1): "8", (4, 0): back_left, (4, 4): back_right}
    for row in range(5):
        for column in range(row + 1):
            if (row, column) not in result:
                result[row, column] = other.pop()
    return result


def _verify_geometry(balls: list[dict]) -> None:
    if len(balls) != 16 or {ball["id"] for ball in balls} != (
            {"cue"} | {str(number) for number in range(1, 16)}):
        raise ValueError("A break rack must contain all 16 distinct balls")
    cue = next(ball for ball in balls if ball["id"] == "cue")
    if not RADIUS < cue["x"] < TABLE.w - RADIUS or not RADIUS < cue["y"] < TABLE.l / 4:
        raise ValueError("Cue is not behind the head line")
    for index, left in enumerate(balls):
        if not RADIUS < left["x"] < TABLE.w - RADIUS or not RADIUS < left["y"] < TABLE.l - RADIUS:
            raise ValueError("Rack ball is outside the playable table")
        for right in balls[index + 1:]:
            if math.hypot(left["x"] - right["x"], left["y"] - right["y"]) < MIN_SEPARATION:
                raise ValueError("Break rack contains touching or overlapping balls")


def make_varied_break(seed: int) -> dict:
    """Return a full legal break task for a reproducible, physically varied rack."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Rack seed must be a nonnegative 63-bit integer")
    rng = random.Random(11_202_600 + seed)
    ball_ids = _rack_ids(rng)
    spacing = 2 * RADIUS + rng.uniform(0.0007, 0.0014)
    angle = rng.uniform(-1.8, 1.8)
    offset_x = rng.uniform(-0.018, 0.018)
    offset_y = rng.uniform(-0.012, 0.012)
    rotation = math.radians(angle)
    sine, cosine = math.sin(rotation), math.cos(rotation)
    apex_x, apex_y = TABLE.w / 2 + offset_x, TABLE.l * 0.68 + offset_y
    balls = [{"id": "cue", "x": round(TABLE.w / 2, 5),
              "y": round(TABLE.l * 0.19, 5)}]
    for row in range(5):
        for column in range(row + 1):
            dx = (column - row / 2) * spacing
            dy = row * spacing * math.sqrt(3) / 2
            x = apex_x + dx * cosine - dy * sine + rng.uniform(-0.0001, 0.0001)
            y = apex_y + dx * sine + dy * cosine + rng.uniform(-0.0001, 0.0001)
            balls.append({"id": ball_ids[row, column],
                          "x": round(x, 5), "y": round(y, 5)})
    balls.sort(key=lambda ball: (ball["id"] != "cue",
                                 int(ball["id"]) if ball["id"] != "cue" else 0))
    state = {"id": seed, "phase": "break", "placement": "behind_line",
             "group": "open", "balls": balls,
             "rack_parameters": {"spacing_m": round(spacing, 8),
                                 "rotation_deg": round(angle, 8),
                                 "offset_x_m": round(offset_x, 8),
                                 "offset_y_m": round(offset_y, 8)},
             "rack_ids": {f"{row},{column}": ball_ids[row, column]
                          for row in range(5) for column in range(row + 1)}}
    validate_task(state)
    _verify_geometry(balls)
    return state
