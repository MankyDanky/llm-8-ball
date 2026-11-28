"""Shot reward for potting, cue-ball position, and effective legal safeties.

Pooltool and the playable game's foul, pocket, group, and turn rules remain the
authority. Only the training scalar changes from v3. Opportunity is a cheap
geometry proxy for the next player's best direct pot; it is advisory rather
than a replacement for full-game evaluation.
"""

from __future__ import annotations

import math

import pooltool as pt

from physics_v2.engine import legal_targets, score, simulate
from physics_v3.planner import build_hints
from physics_v3.reward import grade_shot as grade_v3_shot
from physics_v3.schema import ParsedShot


def successor_state(task: dict, shot: ParsedShot, system: pt.System,
                    physics: dict) -> dict | None:
    """Apply Game.play's state transition to a simulation already in memory.

    A legal called pot keeps the same player. An uncalled legal shot passes the
    turn. Fouls and eight-ball endings do not need a scored successor.
    """
    potted = set(physics["pocketed"])
    if "8" in potted:
        return None
    turn = task.get("turn", 0)
    groups = list(task.get("groups", [task["group"],
                                   "open" if task["group"] == "open" else
                                   "stripes" if task["group"] == "solids" else "solids"]))
    was_break = task["phase"] == "break"
    phase = "regular"
    balls = [{"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
              "y": round(float(ball.state.rvw[0][1]), 5)}
             for name, ball in system.balls.items() if name not in potted]
    if "cue" in potted:
        # Foul successors are returned only for parity diagnostics. The actual
        # cue respot uses the same deterministic helper as the playable game.
        from play.server import free_cue_position
        x, y = free_cue_position(balls)
        balls.append({"id": "cue", "x": round(x, 5), "y": round(y, 5)})
    if groups[turn] == "open" and not physics["foul"]:
        if physics["called_pot"] and shot.action.call_ball != "8":
            group = "solids" if int(shot.action.call_ball) < 8 else "stripes"
            groups[turn] = group
            groups[1 - turn] = "stripes" if group == "solids" else "solids"
    retained = not physics["foul"] and (
        bool(potted - {"cue"}) if was_break else physics["called_pot"]
    )
    next_turn = turn if retained else 1 - turn
    return {"phase": phase, "placement": "anywhere" if physics["foul"] else "none",
            "group": groups[next_turn], "balls": balls, "turn": next_turn,
            "groups": groups, "retained": retained,
            "legal_targets": sorted(legal_targets({"group": groups[next_turn], "balls": balls}),
                                    key=int)}


def next_pot_opportunity(task: dict) -> float:
    """Score the most accessible legal direct pot on the successor table.

    Clear stationary-ball paths, cut angle, cue travel, and object travel all
    matter. Recomputing legal_targets after a final group ball is pocketed is
    crucial: the eight becomes the next target in precisely that case.
    """
    best = 0.0
    for hint in build_hints(task, limit=100):
        if not (hint["ghost_reachable"] and hint["cue_lane_clear"] and
                hint["object_lane_clear"]):
            continue
        cut = math.exp(-((hint["cut_deg"] / 52.0) ** 2))
        cue = math.exp(-max(0.0, hint["cue_distance"] - 0.25) / 1.2)
        obj = math.exp(-max(0.0, hint["object_distance"] - 0.25) / 1.6)
        best = max(best, cut * cue * obj)
    return round(best, 6)


def grade_shot(task: dict, shot: ParsedShot,
               system: pt.System | None = None,
               physics: dict | None = None) -> tuple[float, dict]:
    """Grade one action on [0,1] using the identical physical shot as v3."""
    if system is None:
        system = simulate(task, shot.action)
    if physics is None:
        _, physics = score(task, shot.action, system)
    base, details = grade_v3_shot(task, shot, system, physics)
    kind = details["reward_kind"]
    successor = None
    opportunity = None
    reward = base
    if kind == "called_pot":
        successor = successor_state(task, shot, system, physics)
        assert successor is not None and successor["retained"]
        opportunity = next_pot_opportunity(successor)
        reward = min(0.95, base + 0.15 * opportunity)
    elif kind == "legal_safety":
        successor = successor_state(task, shot, system, physics)
        assert successor is not None and not successor["retained"]
        opportunity = next_pot_opportunity(successor)
        reward = 0.06 + 0.24 * (1.0 - opportunity)
    reward = round(float(max(0.0, min(1.0, reward))), 6)
    details.update(reward_v3=base, successor_opportunity=opportunity,
                   successor_group=successor["group"] if successor else None,
                   successor_turn=successor["turn"] if successor else None,
                   reward_v6=reward)
    return reward, details
