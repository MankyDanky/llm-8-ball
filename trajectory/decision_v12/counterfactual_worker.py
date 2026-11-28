"""Replay v11 actor shots inside the staged guarded v12 runtime.

This module reads a JSON array from stdin and writes one JSON array to
stdout. It makes no Trajectory calls. The caller compares each resulting
event with the native v11 event before accepting a counterfactual reward.
"""

from __future__ import annotations

import json
import sys

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import _play_parsed, game_from_state
from decision_v12.reward import first_shot_quality, score_decision
from physics_v2.engine import simulate, validate_task
from physics_v3.schema import parse_shot


def replay_one(row: dict) -> dict:
    if simulate.__module__ != "physics_v8.guard":
        raise RuntimeError("Replay requires the staged guarded physics shim")
    trajectory_id = row["trajectory_id"]
    index, raw, outcome = row["index"], row["raw"], row["outcome"]
    if not isinstance(trajectory_id, str) or not trajectory_id:
        raise ValueError("Replay row lacks a trajectory ID")
    if type(index) is not int or not 0 <= index < 75:
        raise ValueError("Invalid pinned development state index")
    if not isinstance(raw, str) or outcome not in (0.0, 1.0):
        raise ValueError("Replay requires a valid actor response and finished outcome")
    state = load_pilot_state(index, "test")
    game = game_from_state(state)
    validate_task(game.task())
    parsed = parse_shot(raw, game.task())
    event = _play_parsed(game, parsed)
    quality, quality_details = first_shot_quality(
        state, game, event, parsed.intent)
    reward, details = score_decision(
        outcome=outcome, first_event=event, immediate_quality=quality,
        quality_details=quality_details)
    return {"trajectory_id": trajectory_id, "index": index,
            "state_sha256": state["state_sha256"],
            "first_event": event, "reward_v12": reward,
            "reward_details_v12": details}


def main() -> None:
    rows = json.load(sys.stdin)
    if not isinstance(rows, list):
        raise ValueError("Replay input must be a list")
    json.dump([replay_one(row) for row in rows], sys.stdout,
              separators=(",", ":"), allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
