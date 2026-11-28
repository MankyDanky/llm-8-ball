"""Dual-continuation reward for the same unrestricted playable first shot.

The v18 native screen's 24-search outcome disagreed too often with a separate
8-search continuation. V19 records both deterministic physical outcomes and
uses equal weights, with the original first-event tactical term. Foul and
invalid-action semantics remain unchanged. The third-policy audit is separate.
"""

from __future__ import annotations

from dataclasses import dataclass

from decision_v10.harness import _play_parsed, continue_game, game_from_state
from diverse_collection_v3.reward import HybridGrade
from diverse_collection_v5.reward import grade_response as primary_grade
from league_v4.opponents import PhysicsSearchOpponent
from physics_v3.schema import parse_shot


PRIMARY_WEIGHT = .45
ALTERNATE_WEIGHT = .45
TACTICAL_WEIGHT = .10
ALTERNATE_SEARCH_BUDGET = 8
FOLLOWUP_SHOT_CAP = 40


@dataclass(frozen=True)
class DualGrade:
    primary: HybridGrade
    reward: float
    alternate_winner: int | None
    alternate_outcome: float | None
    alternate_followup_shots: int

    def summary(self) -> dict:
        return {**self.primary.summary(), "reward": self.reward,
                "alternate_winner": self.alternate_winner,
                "alternate_outcome": self.alternate_outcome,
                "alternate_followup_shots": self.alternate_followup_shots}


def grade_response(raw: str, state: dict) -> DualGrade:
    """Replay one free actor shot, then two frozen physical continuations."""
    primary = primary_grade(raw, state)
    if primary.kind != "continued_game":
        return DualGrade(primary, primary.reward, None, None, 0)
    actor = state["turn"]
    game = game_from_state(state)
    parsed = parse_shot(raw, game.task())
    first = _play_parsed(game, parsed)
    if first != primary.first_event or first["foul"] or game.winner is not None:
        raise ValueError("Dual reward first-shot physical replay differs")
    alternate_winner, alternate_followup = continue_game(
        game, policy=PhysicsSearchOpponent(ALTERNATE_SEARCH_BUDGET),
        max_followup_shots=FOLLOWUP_SHOT_CAP)
    if alternate_winner is None:
        raise RuntimeError("Alternate continuation exceeded 40 follow-up shots")
    alternate_outcome = float(alternate_winner == actor)
    reward = round(PRIMARY_WEIGHT * primary.continuation_outcome +
                   ALTERNATE_WEIGHT * alternate_outcome +
                   TACTICAL_WEIGHT * primary.tactical_reward, 6)
    return DualGrade(primary, reward, alternate_winner,
                     alternate_outcome, alternate_followup)
