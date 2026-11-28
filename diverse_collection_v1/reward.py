"""Outcome grades for three rare but useful one-shot pool skills.

All rule decisions and ball motion come from the guarded playable Game.play.
The safety grade is a measurable defensive proxy, not a claim that the shot
will win a full game. Intent alone never earns a positive import grade.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from decision_v10.harness import _play_parsed, game_from_state
from physics_v2.engine import TABLE
from physics_v3.schema import parse_shot
from physics_v6.reward import next_pot_opportunity


RACK_CENTER = (TABLE.w / 2, TABLE.l * .68)
IMPORT_THRESHOLD = .78
MIN_DEFENSE_DROP = .15
MAX_OPP_AFTER = .50
MIN_BREAK_SPREAD = .30
MIN_SPIN_GAIN = .15
MIN_SPIN_CUE_SHIFT = .05
MIN_SPIN_NEXT_OPPORTUNITY = .25


@dataclass(frozen=True)
class Grade:
    reward: float
    kind: str
    schema_valid: bool
    intent: str | None
    event: dict | None
    metrics: dict
    invalid_action: str | None = None

    def summary(self) -> dict:
        return asdict(self)


def opponent_opportunity(game, actor_seat: int) -> float:
    return next_pot_opportunity(game.task(1 - actor_seat))


def break_spread(game) -> float:
    """Mean radial displacement of remaining object balls from rack center."""
    distances = [math.dist((ball["x"], ball["y"]), RACK_CENTER)
                 for ball in game.balls if ball["id"] != "cue"]
    return sum(distances) / len(distances) if distances else 0.0


def _cue_xy(game) -> tuple[float, float]:
    cue = next(ball for ball in game.balls if ball["id"] == "cue")
    return cue["x"], cue["y"]


def _grade_position(state: dict, game, parsed, event: dict, actor: int) -> Grade:
    """Compare the same called pot with side spin set to exactly zero.

    All other controls, cue placement, and the call stay identical. Both
    guarded replays must legally make the call and retain the turn. This
    isolates an actual successor-position gain, not merely nonzero spin.
    """
    if not event["called_pot"] or game.turn != actor:
        return Grade(.05, "no_retained_called_pot", True, parsed.intent, event, {})
    zero_game = game_from_state(state)
    zero_raw = json.dumps({**parsed.payload, "side_spin": 0}, separators=(",", ":"))
    zero_parsed = parse_shot(zero_raw, zero_game.task())
    zero_event = _play_parsed(zero_game, zero_parsed)
    if (zero_event["foul"] or not zero_event["called_pot"] or
            zero_game.turn != actor or zero_game.winner is not None):
        return Grade(.60, "zero_spin_comparator_did_not_retain", True,
                     parsed.intent, event,
                     {"zero_spin_foul": zero_event["foul"],
                      "zero_spin_called_pot": zero_event["called_pot"]})
    spin_next = next_pot_opportunity(game.task(actor))
    zero_next = next_pot_opportunity(zero_game.task(actor))
    gain = round(spin_next - zero_next, 6)
    cue_shift = round(math.dist(_cue_xy(game), _cue_xy(zero_game)), 6)
    useful = (gain >= MIN_SPIN_GAIN and
              spin_next >= MIN_SPIN_NEXT_OPPORTUNITY and
              cue_shift >= MIN_SPIN_CUE_SHIFT)
    reward = round(min(.94, .82 + .20 * gain), 6) if useful else .60
    return Grade(reward, "effective_spin_position" if useful else
                 "no_material_spin_position_gain", True, parsed.intent, event,
                 {"spin_next_opportunity": spin_next,
                  "zero_spin_next_opportunity": zero_next,
                  "opportunity_gain": gain, "cue_shift_m": cue_shift,
                  "zero_spin_called_pot": zero_event["called_pot"],
                  "zero_spin_foul": zero_event["foul"]})


def grade_response(raw: str, state: dict) -> Grade:
    """Replay one full v3 action through actual guarded playable rules.

    Invalid actor JSON is scored zero. Engine failures propagate so the
    calling harness marks ERROR and never mislabels a simulation fault.
    """
    game = game_from_state(state)
    actor = game.turn
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError) as exc:
        return Grade(0.0, "invalid_action", False, None, None, {}, str(exc))
    scenario = state["scenario"]
    if scenario not in {"break", "safety", "position"}:
        raise ValueError(f"Unsupported collection scenario: {scenario}")
    before_opp = opponent_opportunity(game, actor) if scenario == "safety" else None
    event = _play_parsed(game, parsed)
    if event["winner_after"] == actor and not event["foul"]:
        return Grade(1.0, "legal_win", True, parsed.intent, event,
                     {"opponent_before": before_opp})
    if event["foul"] or event["winner_after"] is not None:
        return Grade(0.0, "foul_or_loss", True, parsed.intent, event,
                     {"opponent_before": before_opp})
    if scenario == "break":
        spread = break_spread(game)
        potted = len(set(event["pocketed"]) - {"cue"})
        useful = spread >= MIN_BREAK_SPREAD or potted > 0
        # Legality is supplied by Game.play, not by a model-declared intent or
        # a power threshold. A wide legal spread without a pot is valuable.
        reward = round(min(.90, .82 + .10 * spread), 6) if useful else .20
        return Grade(reward, "useful_legal_break" if useful else "weak_legal_break",
                     True, parsed.intent, event,
                     {"spread_m": round(spread, 6), "object_balls_potted": potted})
    if scenario == "position":
        return _grade_position(state, game, parsed, event, actor)
    after_opp = opponent_opportunity(game, actor)
    drop = before_opp - after_opp
    turnover = game.turn == 1 - actor and game.placement == "none"
    useful = turnover and before_opp >= .25 and drop >= MIN_DEFENSE_DROP and after_opp <= MAX_OPP_AFTER
    if useful:
        reward = round(min(.94, .82 + .30 * drop), 6)
        kind = "effective_legal_defense"
    elif event["called_pot"]:
        reward, kind = .60, "called_pot_in_safety_state"
    else:
        reward, kind = .10 if turnover else .02, "ineffective_defense"
    return Grade(reward, kind, True, parsed.intent, event,
                 {"opponent_before": before_opp, "opponent_after": after_opp,
                  "opportunity_drop": round(drop, 6), "clean_turnover": turnover})
