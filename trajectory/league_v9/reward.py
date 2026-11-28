"""Game-outcome reward with rule-aligned, successor-state shot quality.

The one-shot proxy comes from ``physics_v6.reward.next_pot_opportunity``. It
does not replace the terminal game outcome; it distinguishes candidate shots
inside a win/loss group so GSPO has more useful training signal.
"""

from __future__ import annotations

from physics_v6.reward import next_pot_opportunity


SHAPING_WEIGHT = 0.20


def transition_quality(before: dict, after_game: object, event: dict,
                       intent: str) -> tuple[float, dict]:
    """Score a simulated shot using the actual next player's legal table state.

    ``after_game`` is the same playable ``Game`` used for the transition. No
    additional or approximate physics transition is applied. A terminal foul
    scores zero, while a legal eight-ball finish scores one. For nonterminal
    shots, the geometry proxy checks the next legal direct-pot opportunity.
    The actor can still choose banks, kicks, spin, and any legal safety.
    """
    if intent not in {"pot", "safety", "break"}:
        raise ValueError("Unexpected shot intent")
    if event["foul"]:
        return 0.0, {"kind": "foul", "successor_opportunity": None}
    if "8" in event["pocketed"]:
        return 1.0, {"kind": "legal_eight", "successor_opportunity": None}
    if before["phase"] == "break":
        reward = min(0.50, 0.18 + 0.08 * len(set(event["pocketed"]) - {"cue"}))
        return round(reward, 6), {"kind": "legal_break", "successor_opportunity": None}

    if event["called_pot"]:
        # A called pot retains the actor's turn under Game.play. The legal
        # target set is recomputed after the shot, including a newly legal 8.
        assert after_game.turn == event["player"]
        opportunity = next_pot_opportunity(after_game.task())
        reward = 0.58 + 0.30 * opportunity
        kind = "called_pot"
    else:
        assert after_game.turn != event["player"]
        opportunity = next_pot_opportunity(after_game.task())
        if intent == "safety":
            reward = 0.15 + 0.55 * (1.0 - opportunity)
            kind = "legal_safety"
        else:
            reward = 0.05 + 0.35 * (1.0 - opportunity)
            kind = "missed_call"
    return round(reward, 6), {
        "kind": kind, "successor_opportunity": opportunity,
        "successor_group": after_game.groups[after_game.turn],
        "successor_turn": after_game.turn,
    }


def match_reward(outcome: float, qualities: list[float]) -> tuple[float, float]:
    """Every win outranks every draw, and every draw outranks every loss.

    With shaping weight 0.20, a loss is at most 0.20, a draw is 0.40–0.60,
    and a win is at least 0.80, regardless of shot quality.
    """
    if outcome not in {0.0, 0.5, 1.0}:
        raise ValueError("Outcome must be loss, draw, or win")
    if any(not 0.0 <= quality <= 1.0 for quality in qualities):
        raise ValueError("Shot quality must be within [0, 1]")
    quality = sum(qualities) / len(qualities) if qualities else 0.5
    reward = (1.0 - SHAPING_WEIGHT) * outcome + SHAPING_WEIGHT * quality
    return round(reward, 6), round(quality, 6)


def strategic_shot_reward(before: dict, after_game: object, event: dict,
                          intent: str) -> tuple[float, dict]:
    """Reusable single-decision curriculum signal from the same transition.

    A later one-trainable-shot spec can use this scalar for precise credit
    assignment. Its held-out full-game gate must still establish improvement.
    """
    quality, details = transition_quality(before, after_game, event, intent)
    return quality, details
