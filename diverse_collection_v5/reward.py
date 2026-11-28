"""One unrestricted shot, then a fixed guarded full-game continuation.

The first shot is executed exactly once by the playable Game.play path. Its
actual foul, call, turn, group and winner decisions are authoritative. A small
successor-table term supplies position and defense signal when the fixed
continuation produces the same terminal result for different clean shots.
"""

from __future__ import annotations

import json

from decision_v10.harness import (FOLLOWUP_SHOT_CAP, SEARCH_SIMULATIONS,
                                  _play_parsed, continue_game, game_from_state)
from decision_v10.opponent import GuardedSearchOpponent
from diverse_collection_v1.reward import break_spread
from diverse_collection_v3.reward import HybridGrade, OUTCOME_WEIGHT, TACTICAL_WEIGHT
from physics_v3.schema import parse_shot
from physics_v6.reward import next_pot_opportunity
from physics_v8.guard import PhysicsStateError


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 6)


def _tactical_reward(state: dict, game, parsed, event: dict,
                     opponent_before: float | None) -> tuple[float, str, dict]:
    """Grade the physical successor regardless of its dataset stratum.

    A clean non-pot can earn a defensive score in any regular state. The
    actor's declared intent is recorded, but it does not itself earn reward;
    a missed called pot with a good leave is still a physical defensive leave.
    """
    actor = state["turn"]
    metrics: dict = {"intent": parsed.intent}
    if state["phase"] == "break":
        spread = break_spread(game)
        potted = len(set(event["pocketed"]) - {"cue"})
        useful = spread >= .30 or potted > 0
        value = min(.90, .82 + .10 * spread) if useful else .10 + .40 * spread
        metrics.update(spread_m=round(spread, 6), object_balls_potted=potted)
        return _clamp(value), "useful_legal_break" if useful else "weak_legal_break", metrics

    if event["called_pot"] and game.turn == actor:
        own_after = next_pot_opportunity(game.task(actor))
        zero_after = own_after
        zero_valid_pot = True
        zero_physics_valid = True
        gain = 0.0
        if parsed.payload["side_spin"] != 0:
            zero_game = game_from_state(state)
            zero_raw = json.dumps({**parsed.payload, "side_spin": 0},
                                  separators=(",", ":"))
            zero_parsed = parse_shot(zero_raw, zero_game.task())
            try:
                zero_event = _play_parsed(zero_game, zero_parsed)
            except PhysicsStateError:
                # The actor's valid physical shot remains graded. A private
                # counterfactual solver error contributes no spin bonus.
                zero_physics_valid = False
                zero_valid_pot = False
                zero_after = 0.0
            else:
                zero_valid_pot = (not zero_event["foul"] and
                                  zero_event["called_pot"] and
                                  zero_game.winner is None and
                                  zero_game.turn == actor)
                zero_after = (next_pot_opportunity(zero_game.task(actor))
                              if zero_valid_pot else 0.0)
                if zero_valid_pot:
                    gain = max(0.0, own_after - zero_after)
        metrics.update(own_after=own_after, zero_spin_after=zero_after,
                       zero_spin_called_pot=zero_valid_pot,
                       zero_spin_physics_valid=zero_physics_valid,
                       positive_spin_gain=round(gain, 6))
        return _clamp(min(.95, .42 + .40 * own_after + .13 * gain)), \
            "retained_called_pot", metrics

    if game.turn == 1 - actor and game.placement == "none":
        opponent_after = next_pot_opportunity(game.task(1 - actor))
        drop = max(0.0, (opponent_before or 0.0) - opponent_after)
        metrics.update(opponent_before=opponent_before,
                       opponent_after=opponent_after,
                       positive_drop=round(drop, 6),
                       declared_safety=parsed.intent == "safety")
        value = min(.94, .10 + .65 * (1.0 - opponent_after) + .30 * drop)
        return _clamp(value), "clean_defensive_leave", metrics

    return .02, "clean_nonretained_shot", metrics


def grade_response(raw: str, state: dict, *,
                   search_simulations: int = SEARCH_SIMULATIONS,
                   followup_cap: int = FOLLOWUP_SHOT_CAP) -> HybridGrade:
    """Return a native [0,1] grade or raise on an ungradeable physics error.

    The only trainable action is the first full-control JSON shot. An invalid
    action or a physically checked foul gets zero. Clean first shots receive
    90% eventual winner under the fixed search player for both seats and 10%
    physical tactical quality. A 40-shot cap is an error, never a loss label.
    """
    game = game_from_state(state)
    actor = state["turn"]
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError) as exc:
        return HybridGrade(0.0, "invalid_action", False, 0.0,
                           "invalid_action", 0.0, 1 - actor, 0,
                           None, {}, str(exc))

    opponent_before = (next_pot_opportunity(game.task(1 - actor))
                       if state["phase"] == "regular" else None)
    first = _play_parsed(game, parsed)
    if first["winner_after"] == actor and not first["foul"]:
        return HybridGrade(1.0, "first_shot_win", True, 1.0,
                           "legal_win", 1.0, actor, 0, first,
                           {"intent": parsed.intent})
    if first["winner_after"] == 1 - actor:
        return HybridGrade(0.0, "first_shot_foul" if first["foul"] else
                           "first_shot_loss", True, 0.0,
                           "foul_or_loss", 0.0, 1 - actor, 0,
                           first, {"intent": parsed.intent})
    if first["foul"]:
        return HybridGrade(0.0, "first_shot_foul", True, 0.0,
                           "foul", None, None, 0, first,
                           {"intent": parsed.intent})

    tactical, tactical_kind, metrics = _tactical_reward(
        state, game, parsed, first, opponent_before)
    winner, followup = continue_game(
        game, policy=GuardedSearchOpponent(search_simulations),
        max_followup_shots=followup_cap)
    if winner is None:
        raise RuntimeError(f"Game exceeded {followup_cap} follow-up shots")
    outcome = float(winner == actor)
    reward = round(OUTCOME_WEIGHT * outcome + TACTICAL_WEIGHT * tactical, 6)
    return HybridGrade(reward, "continued_game", True, tactical,
                       tactical_kind, outcome, winner, followup,
                       first, metrics)
