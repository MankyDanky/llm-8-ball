"""Continuous tactical rewards for the unchanged unrestricted v3 shot action.

The previous rare-shot collector gave most unsuccessful but legal actions a
constant reward. Group-based RL cannot learn from a group whose outcomes are
all tied. This experimental reward measures the guarded physical successor
for every valid shot. It is not an imported training grade until calibrated on
native model samples, and it is not a substitute for a full-game win gate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from decision_v10.harness import _play_parsed, game_from_state
from diverse_collection_v1.reward import break_spread
from physics_v3.schema import parse_shot
from physics_v6.reward import next_pot_opportunity
from physics_v8.guard import PhysicsStateError


@dataclass(frozen=True)
class DenseGrade:
    reward: float
    kind: str
    schema_valid: bool
    event: dict | None
    metrics: dict
    invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 6)


def grade_response(raw: str, state: dict) -> DenseGrade:
    """Grade one shot with actual guarded Game.play rules and successor table.

    Invalid actor output is a zero. Physics failures propagate so an engine
    error cannot masquerade as a bad shot. The private scenario label and
    any witness are outside the actor's ordinary league-v4 observation.
    """
    scenario = state["scenario"]
    if scenario not in {"break", "safety", "position"}:
        raise ValueError(f"Unsupported scenario: {scenario}")
    game = game_from_state(state)
    actor = game.turn
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError) as exc:
        return DenseGrade(0.0, "invalid_action", False, None, {}, str(exc))

    before_opp = (next_pot_opportunity(game.task(1 - actor))
                  if scenario == "safety" else None)
    event = _play_parsed(game, parsed)
    if event["winner_after"] == actor and not event["foul"]:
        return DenseGrade(1.0, "legal_win", True, event, {})
    if event["foul"] or event["winner_after"] is not None:
        return DenseGrade(0.0, "foul_or_loss", True, event, {})

    if scenario == "break":
        spread = break_spread(game)
        potted = len(set(event["pocketed"]) - {"cue"})
        useful = spread >= .30 or potted > 0
        reward = _clamp(min(.90, .82 + .10 * spread) if useful else
                        .10 + .40 * spread)
        return DenseGrade(reward, "useful_legal_break" if useful else
                          "weak_legal_break", True, event,
                          {"spread_m": round(spread, 6), "object_balls_potted": potted})

    if scenario == "position":
        if not event["called_pot"] or game.turn != actor:
            return DenseGrade(.05, "no_retained_called_pot", True, event, {})
        own_after = next_pot_opportunity(game.task(actor))
        zero_valid_pot = True
        zero_after = own_after
        zero_physics_valid = True
        if parsed.payload["side_spin"] != 0:
            zero_game = game_from_state(state)
            zero_raw = json.dumps({**parsed.payload, "side_spin": 0},
                                  separators=(",", ":"))
            zero_parsed = parse_shot(zero_raw, zero_game.task())
            try:
                zero_event = _play_parsed(zero_game, zero_parsed)
            except PhysicsStateError:
                # A private counterfactual solver failure must not mislabel a
                # valid actor action. It simply supplies no spin bonus.
                zero_physics_valid = False
                zero_valid_pot = False
                zero_after = 0.0
            else:
                zero_valid_pot = (not zero_event["foul"] and
                                  zero_event["called_pot"] and
                                  zero_game.winner is None and zero_game.turn == actor)
                zero_after = (next_pot_opportunity(zero_game.task(actor))
                              if zero_valid_pot else 0.0)
        gain = max(0.0, own_after - zero_after) if zero_valid_pot else 0.0
        # Most of the reward is actual next-turn pot access. Side spin earns
        # extra credit only when it improves that access in the same shot.
        reward = _clamp(min(.95, .42 + .40 * own_after + .13 * gain))
        return DenseGrade(reward, "retained_called_pot", True, event,
                          {"own_after": own_after,
                           "zero_spin_after": zero_after,
                           "positive_spin_gain": round(gain, 6),
                           "zero_spin_called_pot": zero_valid_pot,
                           "zero_spin_physics_valid": zero_physics_valid})

    # Safety tasks were selected with a viable defense witness. Score the
    # actual change in the opponent's next legal direct-pot opportunity.
    if game.turn == actor and event["called_pot"]:
        own_after = next_pot_opportunity(game.task(actor))
        return DenseGrade(_clamp(.40 + .25 * own_after), "offense_in_safety_state",
                          True, event, {"own_after": own_after})
    if game.turn != 1 - actor or game.placement != "none":
        return DenseGrade(.02, "no_clean_turnover", True, event, {})
    after_opp = next_pot_opportunity(game.task(1 - actor))
    drop = max(0.0, before_opp - after_opp)
    reward = _clamp(min(.94, .10 + .65 * (1.0 - after_opp) + .30 * drop))
    return DenseGrade(reward, "clean_defense", True, event,
                      {"opponent_before": before_opp,
                       "opponent_after": after_opp,
                       "positive_drop": round(drop, 6)})
