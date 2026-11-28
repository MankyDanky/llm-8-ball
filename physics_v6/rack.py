"""Seeded, legal rack geometry variation for the same Pooltool table.

Ball identities are still assigned by the existing rack builder. A small
rotation about the apex and a small increase in row spacing represent ordinary
rack setup variation; no ball is teleported after the opening shot.
"""

from __future__ import annotations

import math
import random

from physics_v2.engine import TABLE, validate_task
from play.server import make_break


def make_varied_break(seed: int) -> dict:
    rack = make_break(seed, random.Random(seed))
    rng = random.Random(seed ^ 0x8B11A9E)
    angle = math.radians(rng.uniform(-1.5, 1.5))
    spacing = rng.uniform(1.0, 1.025)
    center_x, apex_y = TABLE.w / 2, TABLE.l * 0.68
    cosine, sine = math.cos(angle), math.sin(angle)
    for ball in rack["balls"]:
        if ball["id"] == "cue":
            continue
        x = (ball["x"] - center_x) * spacing
        y = (ball["y"] - apex_y) * spacing
        ball["x"] = round(center_x + cosine * x - sine * y, 5)
        ball["y"] = round(apex_y + sine * x + cosine * y, 5)
    validate_task(rack)
    return rack
