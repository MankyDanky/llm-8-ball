"""Dense first-shot quality plus a completed frozen-continuation outcome.

The quality proxy reads the successor immediately after the actor's shot.
It never reads the later frozen continuation's terminal table. Full-game
promotion remains a separate, independent measurement.
"""

from __future__ import annotations

from league_v9.reward import transition_quality


OUTCOME_WEIGHT = 0.75
QUALITY_WEIGHT = 0.25


def first_shot_quality(before: dict, after_game: object, event: dict,
                       intent: str) -> tuple[float, dict]:
    """Use the exact guarded Game.play successor for immediate quality."""
    if event["foul"]:
        return 0.0, {"kind": "foul", "successor_opportunity": None}
    if getattr(after_game, "winner", None) is not None:
        if (after_game.winner != event["player"] or
                "8" not in event["pocketed"]):
            raise ValueError("Unexpected non-foul terminal first shot")
        return 1.0, {"kind": "legal_eight", "successor_opportunity": None}
    quality, details = transition_quality(before, after_game, event, intent)
    if not 0.0 <= quality <= 1.0:
        raise ValueError("First-shot quality must be in [0, 1]")
    return quality, details


def score_decision(*, outcome: float, first_event: dict,
                   immediate_quality: float,
                   quality_details: dict) -> tuple[float, dict]:
    """Give fouls zero, legal actor 8 wins one, other shots a mixed grade."""
    if outcome not in (0.0, 1.0):
        raise ValueError("Only finished games have a decision reward")
    if not 0.0 <= immediate_quality <= 1.0:
        raise ValueError("First-shot quality must be in [0, 1]")
    if first_event["foul"]:
        reward = 0.0
    elif quality_details["kind"] == "legal_eight":
        if outcome != 1.0 or "8" not in first_event["pocketed"]:
            raise ValueError("Legal actor eight must win the finished game")
        reward = 1.0
    else:
        reward = round(OUTCOME_WEIGHT * outcome +
                       QUALITY_WEIGHT * immediate_quality, 6)
    return reward, {**quality_details,
                    "immediate_quality": immediate_quality,
                    "continuation_outcome": outcome,
                    "outcome_weight": OUTCOME_WEIGHT,
                    "quality_weight": QUALITY_WEIGHT}
