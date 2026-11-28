"""Strict, full-control shot contract for the next 8-ball training spec.

The physical action is still ``physics_v2.engine.Action``. This module rejects
malformed or silently ignored fields before the shot reaches that engine.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from physics_v2.engine import Action, TABLE, legal_targets, validate_task


PHYSICAL_FIELD_ORDER = (
    "angle_deg", "power", "side_spin", "top_spin", "elevation_deg",
)
PHYSICAL_FIELDS = frozenset(PHYSICAL_FIELD_ORDER)
PLACEMENT_FIELDS = frozenset({"cue_x", "cue_y"})
CALL_FIELDS = frozenset({"call_ball", "call_pocket"})
ALL_FIELDS = PHYSICAL_FIELDS | PLACEMENT_FIELDS | CALL_FIELDS | {"intent"}


@dataclass(frozen=True)
class ParsedShot:
    """Validated player intent and unrestricted physical shot parameters."""

    intent: str
    action: Action
    payload: dict


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate shot field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_shot(raw: str, task: dict) -> ParsedShot:
    """Parse one canonical JSON shot while preserving the full game action range.

    Every shot specifies angle, power, both spin offsets and cue elevation. A
    player with ball in hand also specifies both cue coordinates. Regular shots
    declare either a legal called pot or an uncalled safety. Breaks use the
    distinct ``break`` intent and have no call.
    """
    validate_task(task)
    if not isinstance(raw, str):
        raise ValueError("Shot must be a JSON string")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object,
                               parse_constant=_reject_constant)
    try:
        obj = decoder.decode(raw.strip())
    except json.JSONDecodeError as exc:
        # Managed models sometimes correct an earlier shot in the same answer.
        # Use the last *complete* JSON object, as the playable v2 interface did.
        # The selected object still has to pass every strict field check below.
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

    unknown = obj.keys() - ALL_FIELDS
    if unknown:
        raise ValueError(f"Unknown shot field(s): {', '.join(sorted(unknown))}")
    missing = PHYSICAL_FIELDS - obj.keys()
    if missing:
        raise ValueError(f"Missing physical field(s): {', '.join(sorted(missing))}")
    for key in PHYSICAL_FIELDS:
        value = obj[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")

    if task["placement"] == "none":
        if obj.keys() & PLACEMENT_FIELDS:
            raise ValueError("Cue placement is unavailable for this shot")
    else:
        if not PLACEMENT_FIELDS <= obj.keys():
            raise ValueError("Both cue_x and cue_y are required for ball in hand")
        for key in PLACEMENT_FIELDS:
            value = obj[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")

    intent = obj.get("intent")
    if task["phase"] == "break":
        if intent != "break":
            raise ValueError("A break must use intent=break")
        if obj.keys() & CALL_FIELDS:
            raise ValueError("A break cannot call a ball or pocket")
    elif intent == "pot":
        if not CALL_FIELDS <= obj.keys():
            raise ValueError("A pot must call a legal ball and pocket")
        if not isinstance(obj["call_ball"], str) or obj["call_ball"] not in legal_targets(task):
            raise ValueError("call_ball must name a legal target")
        if not isinstance(obj["call_pocket"], str) or obj["call_pocket"] not in TABLE.pockets:
            raise ValueError("call_pocket must name a table pocket")
    elif intent == "safety":
        if obj.keys() & CALL_FIELDS:
            raise ValueError("A safety cannot call a ball or pocket")
    else:
        raise ValueError("A regular shot must use intent=pot or intent=safety")

    # The existing engine enforces the physical ranges, spin contact radius,
    # cue-position bounds and collision-free placement. It normalizes angles.
    action = Action.parse(json.dumps({k: v for k, v in obj.items() if k != "intent"}), task)
    payload = {"intent": intent}
    payload.update({key: getattr(action, key) for key in PHYSICAL_FIELD_ORDER})
    if action.cue_x is not None:
        payload.update(cue_x=action.cue_x, cue_y=action.cue_y)
    if action.call_ball is not None:
        payload.update(call_ball=action.call_ball, call_pocket=action.call_pocket)
    return ParsedShot(intent=intent, action=action, payload=payload)
