"""Replay one native model shot under two deterministic search continuations.

This runs only inside a temporary, byte-pinned decision-v12 staging context.
It makes no Trajectory calls and never changes the source game or spec.
"""

from __future__ import annotations

import json
import sys

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import continue_game, game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v9.reward import transition_quality
from physics_v3.schema import parse_shot
from play.server import Game


FOLLOWUP_CAP = 79


def canonical_json(value: object) -> str:
    """Compare JSON values while normalizing local tuples to native JSON arrays."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def replay_one(row: dict) -> dict:
    globals_ = Game.play.__globals__
    if (getattr(globals_.get("simulate"), "__module__", None) != "physics_v8.guard"
            or getattr(globals_.get("score"), "__module__", None) != "physics_v8.guard"):
        raise RuntimeError("Counterfactual replay requires guarded playable physics")
    index, raw = row["index"], row["raw"]
    if type(index) is not int or not 0 <= index < 75 or not isinstance(raw, str):
        raise ValueError("Replay needs a pinned test state and valid shot text")
    state = load_pilot_state(index, "test")
    results = []
    first_event = None
    quality = None
    for budget in (8, 24):
        game = game_from_state(state)
        task = game.task()
        parsed = parse_shot(raw, task)
        if canonical_json(parsed.payload) != row["canonical_action"]:
            raise ValueError("Actor shot differs from its audited canonical action")
        game.play(canonical_json({key: value for key, value in parsed.payload.items()
                                  if key != "intent"}), include_animation=False)
        if first_event is None:
            first_event = game.last.copy()
            quality, _ = transition_quality(task, game, first_event, parsed.intent)
        elif canonical_json(game.last) != canonical_json(first_event):
            raise RuntimeError("Identical first shots had different physical events")
        winner, followups = continue_game(
            game, policy=GuardedSearchOpponent(budget),
            max_followup_shots=FOLLOWUP_CAP)
        if winner is None or not 0 <= followups <= FOLLOWUP_CAP:
            raise RuntimeError("Search continuation did not reach a true winner")
        results.append({"search_simulations": budget, "winner": winner,
                        "actor_win": float(winner == state["turn"]),
                        "followup_shots": followups})
    if first_event is None or quality is None:
        raise AssertionError("Missing first-shot replay")
    return {"trajectory_id": row["trajectory_id"], "index": index,
            "state_sha256": state["state_sha256"],
            "canonical_action": row["canonical_action"],
            "first_event": first_event,
            "search8_win": results[0]["actor_win"],
            "search24_win": results[1]["actor_win"],
            "ensemble_win": sum(item["actor_win"] for item in results) / 2,
            "transition_quality_v9": quality,
            "combined_80_20": round(
                0.8 * sum(item["actor_win"] for item in results) / 2
                + 0.2 * quality, 6),
            "continuations": results}


def main() -> None:
    rows = json.load(sys.stdin)
    if not isinstance(rows, list):
        raise ValueError("Replay input must be a JSON array")
    json.dump([replay_one(row) for row in rows], sys.stdout,
              separators=(",", ":"), allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
