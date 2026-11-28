"""A single-shot reward determined mainly by a real game continuation.

Only the first shot is trainable. The fixed continuation is a bounded,
deterministic policy in the same playable simulator. Its outcome is a useful
training target, not a calibrated win probability for human or model play.
"""

from __future__ import annotations


CONTINUATION_WEIGHT = 0.90


def score_decision(*, outcome: float, first_event: dict,
                   first_phase: str, intent: str) -> tuple[float, dict]:
    """Score the actor's actual shot and the fixed-policy game's winner.

    A legal called pot that hands the fixed continuation a losing position
    earns at most 0.10. A defensive shot followed by a win earns at least
    0.925. This avoids the earlier nearly flat legal-pot reward. Any physical
    foul earns zero even if the weak continuation policy later recovers.
    """
    if outcome not in (0.0, 1.0):
        raise ValueError("Only finished games have a decision reward")
    if first_event["foul"]:
        return 0.0, {"kind": "foul", "immediate_quality": 0.0,
                     "continuation_outcome": outcome}
    if first_phase == "break":
        quality = 0.5 if set(first_event["pocketed"]) - {"cue"} else 0.2
        kind = "legal_break"
    elif first_event["called_pot"]:
        quality, kind = 1.0, "legal_called_pot"
    elif intent == "safety":
        quality, kind = 0.25, "legal_safety"
    else:
        quality, kind = 0.10, "missed_call"
    reward = CONTINUATION_WEIGHT * outcome + (1.0 - CONTINUATION_WEIGHT) * quality
    return round(reward, 6), {"kind": kind, "immediate_quality": quality,
                              "continuation_outcome": outcome}
