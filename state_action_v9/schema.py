"""Optional ghost-line angle for called pots, with the v3 full-control action.

An absolute ``angle_deg`` remains valid for every shot. On a called pot only,
``aim_offset_deg`` may replace it. The offset is relative to the straight line
from the actual (possibly placed) cue center to the ghost-ball center, which is
two ball radii behind the called object ball along its pocket line. The result
is converted to the unchanged v3 physical action before simulation.
"""

from __future__ import annotations

import json
import math

from physics_v2.engine import RADIUS, TABLE, legal_targets, validate_task
from physics_v3.schema import (
    ParsedShot, _reject_constant, _unique_object, parse_shot as parse_v3_shot,
)


def _shot_object(raw: str) -> dict:
    """Select the final complete JSON object using the v3 correction policy."""
    if not isinstance(raw, str):
        raise ValueError("Shot must be a JSON string")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object,
                               parse_constant=_reject_constant)
    try:
        obj = decoder.decode(raw.strip())
    except json.JSONDecodeError as exc:
        candidates = []
        for offset, char in enumerate(raw):
            if char != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(raw[offset:])
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(candidate, dict):
                candidates.append(candidate)
        if not candidates:
            raise ValueError("Shot must contain a complete JSON object") from exc
        obj = candidates[-1]
    if not isinstance(obj, dict):
        raise ValueError("Shot must be a JSON object")
    return obj


def _ghost_angle_deg(task: dict, shot: dict) -> float:
    """Geometric pot line for the exact declared ball, pocket and cue position."""
    ball_id, pocket_id = shot.get("call_ball"), shot.get("call_pocket")
    if not isinstance(ball_id, str) or ball_id not in legal_targets(task):
        raise ValueError("call_ball must name a legal target")
    if not isinstance(pocket_id, str) or pocket_id not in TABLE.pockets:
        raise ValueError("call_pocket must name a table pocket")
    ball = next(ball for ball in task["balls"] if ball["id"] == ball_id)
    pocket = TABLE.pockets[pocket_id]
    direction_x = float(pocket.center[0]) - ball["x"]
    direction_y = float(pocket.center[1]) - ball["y"]
    distance = math.hypot(direction_x, direction_y)
    if distance <= 1e-12:
        raise ValueError("Called ball is at the pocket center")
    ghost_x = ball["x"] - 2 * RADIUS * direction_x / distance
    ghost_y = ball["y"] - 2 * RADIUS * direction_y / distance
    if task["placement"] == "none":
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        cue_x, cue_y = cue["x"], cue["y"]
    else:
        cue_x, cue_y = shot.get("cue_x"), shot.get("cue_y")
        if (any(isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) for value in (cue_x, cue_y))):
            raise ValueError("Both finite cue_x and cue_y are required for ball in hand")
    if math.hypot(ghost_x - cue_x, ghost_y - cue_y) <= 1e-12:
        raise ValueError("Cue center coincides with ghost-ball center")
    return math.degrees(math.atan2(ghost_y - cue_y, ghost_x - cue_x)) % 360


def parse_shot(raw: str, task: dict) -> ParsedShot:
    """Parse either angle representation into the exact existing v3 action.

    ``aim_offset_deg`` is permitted only for regular called pots. One of
    ``angle_deg`` and ``aim_offset_deg`` is mandatory, never both. All other
    fields, limits, placement rules, and intent rules remain v3's.
    """
    validate_task(task)
    obj = _shot_object(raw)
    has_angle, has_offset = "angle_deg" in obj, "aim_offset_deg" in obj
    if has_angle == has_offset:
        raise ValueError("Specify exactly one of angle_deg or aim_offset_deg")
    if has_offset:
        if task["phase"] != "regular" or obj.get("intent") != "pot":
            raise ValueError("aim_offset_deg is available only for regular called pots")
        offset = obj["aim_offset_deg"]
        if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset):
            raise ValueError("aim_offset_deg must be a finite number")
        angle = (_ghost_angle_deg(task, obj) + offset) % 360
        obj = {key: value for key, value in obj.items() if key != "aim_offset_deg"}
        obj["angle_deg"] = angle
    return parse_v3_shot(json.dumps(obj, separators=(",", ":")), task)
