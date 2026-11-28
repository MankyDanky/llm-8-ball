"""One unrestricted v3 shot graded mostly by its completed physical game.

The first action is the only trainable output. A deterministic search policy
plays both seats after it. A small tactical term separates outcomes tied under
that continuation for clean first shots. First-shot fouls score zero after
their physical event is checked; an offline audit separately records what the
fixed policy would have done next. This is a pilot until native sample gates pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from decision_v10.harness import (
    FOLLOWUP_SHOT_CAP,
    SEARCH_SIMULATIONS,
    _play_v3,
    continue_game,
    game_from_state,
)
from decision_v10.opponent import GuardedSearchOpponent
from diverse_collection_v2.reward import grade_response as tactical_grade


OUTCOME_WEIGHT = .90
TACTICAL_WEIGHT = 1.0 - OUTCOME_WEIGHT


@dataclass(frozen=True)
class HybridGrade:
    reward: float
    kind: str
    schema_valid: bool
    tactical_reward: float
    tactical_kind: str
    continuation_outcome: float | None
    winner: int | None
    followup_shots: int
    first_event: dict | None
    tactical_metrics: dict
    invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def grade_response(raw: str, state: dict, *,
                   search_simulations: int = SEARCH_SIMULATIONS,
                   followup_cap: int = FOLLOWUP_SHOT_CAP) -> HybridGrade:
    """Replay an actor shot; grade fouls zero and clean shots by game outcome.

    Bad JSON is a scored zero. Solver and continuation failures propagate as
    infrastructure errors, never as poor actor shots. The model may choose
    every control accepted by the playable v3 parser.
    """
    tactical = tactical_grade(raw, state)
    if not tactical.schema_valid:
        return HybridGrade(0.0, "invalid_action", False, 0.0,
                           tactical.kind, 0.0, 1 - state["turn"], 0,
                           None, tactical.metrics, tactical.invalid_action)

    first = tactical.event
    if first is None:
        raise AssertionError("Valid tactical grade has no physical event")
    if first["winner_after"] == 1 - state["turn"]:
        return HybridGrade(0.0, "first_shot_foul" if first["foul"] else
                           "first_shot_loss", True, tactical.reward,
                           tactical.kind, 0.0, 1 - state["turn"], 0,
                           first, tactical.metrics)
    if first["winner_after"] == state["turn"]:
        return HybridGrade(1.0, "first_shot_win", True, tactical.reward,
                           tactical.kind, 1.0, state["turn"], 0,
                           first, tactical.metrics)
    if first["foul"]:
        # A recoverable foul gives the opponent ball in hand. Its reward is
        # fixed, so following a brittle search policy adds no training signal
        # and can turn a valid zero into an ungraded continuation error.
        return HybridGrade(0.0, "first_shot_foul", True, tactical.reward,
                           tactical.kind, None, None, 0,
                           first, tactical.metrics)

    game = game_from_state(state)
    replayed = _play_v3(game, raw)
    if replayed != first:
        raise AssertionError("Tactical and continuation first-shot replays differ")
    winner, followup = continue_game(
        game, policy=GuardedSearchOpponent(search_simulations),
        max_followup_shots=followup_cap)
    if winner is None:
        raise RuntimeError(f"Game exceeded {followup_cap} follow-up shots")
    outcome = float(winner == state["turn"])
    reward = round(OUTCOME_WEIGHT * outcome +
                   TACTICAL_WEIGHT * tactical.reward, 6)
    return HybridGrade(reward, "continued_game", True,
                       tactical.reward, tactical.kind, outcome,
                       winner, followup, first, tactical.metrics)
