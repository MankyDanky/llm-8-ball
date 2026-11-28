"""Shot reward aligned with the playable game's called-shot and 8-ball rules.

This is a curriculum reward for individual decisions. A full-game win/loss
evaluation is still needed to judge strategy and cue-ball positioning.
"""

from __future__ import annotations

import math

import pooltool as pt
from pooltool.constants import pocketed

from physics_v2.engine import TABLE, legal_targets, score, simulate
from physics_v3.schema import ParsedShot


def _called_target_progress(task: dict, shot: ParsedShot,
                            system: pt.System) -> float:
    """Fraction of intended ball-to-pocket distance closed without pocketing."""
    action = shot.action
    if action.call_ball is None or action.call_pocket is None:
        return 0.0
    target = next(ball for ball in task["balls"] if ball["id"] == action.call_ball)
    pocket = TABLE.pockets[action.call_pocket].center
    original = math.hypot(float(pocket[0]) - target["x"],
                          float(pocket[1]) - target["y"])
    if original <= 1e-9:
        return 0.0
    final = system.balls[action.call_ball]
    if final.state.s == pocketed:
        # A wrong-pocket pot loses the turn under the playable rules. Do not
        # turn it into a high-progress near miss.
        return 0.0
    x, y = final.state.rvw[0][:2]
    remaining = math.hypot(float(pocket[0]) - float(x),
                           float(pocket[1]) - float(y))
    return max(0.0, min(1.0, (original - remaining) / original))


def grade_shot(task: dict, shot: ParsedShot,
               system: pt.System | None = None,
               physics: dict | None = None) -> tuple[float, dict]:
    """Simulate and score one unrestricted shot; return reward plus diagnostics.

    The existing physics scorer owns foul and 8-ball legality, matching the
    playable game. Here, a called pot is worth much more than a mere legal
    collision. A safety remains a valid action, with a small curriculum reward.
    """
    if task["phase"] == "break" and shot.intent != "break":
        raise ValueError("Break shots must use break intent")
    if task["phase"] == "regular" and shot.intent not in {"pot", "safety"}:
        raise ValueError("Regular shots must use pot or safety intent")
    if system is None:
        system = simulate(task, shot.action)
    previous_reward = None
    if physics is None:
        previous_reward, physics = score(task, shot.action, system)
    potted = set(physics["pocketed"])
    legal_potted = len(potted & legal_targets(task))
    progress = 0.0

    if physics["foul"]:
        reward, kind = 0.0, "foul"
    elif "8" in potted:
        # Legal, called 8-ball pots and legal 8-on-break end the real game.
        reward, kind = 1.0, "win"
    elif task["phase"] == "break":
        reward = min(0.50, 0.18 + 0.08 * len(potted - {"cue"}))
        kind = "legal_break"
    elif physics["called_pot"]:
        reward = min(0.90, 0.78 + 0.04 * max(0, legal_potted - 1))
        kind = "called_pot"
    elif shot.intent == "pot":
        progress = _called_target_progress(task, shot, system)
        hit_called_ball = physics["first_hit"] == shot.action.call_ball
        reward = 0.04 + 0.04 * hit_called_ball + 0.16 * progress
        kind = "missed_call"
    else:
        reward, kind = 0.06, "legal_safety"

    # The primary scalar is always on [0,1], including unusual multi-pots.
    reward = round(float(max(0.0, min(1.0, reward))), 6)
    details = {
        **physics, "intent": shot.intent, "reward_kind": kind,
        "target_progress": round(progress, 6),
        "terminal_win": kind == "win",
        "terminal_loss": kind == "foul" and "8" in potted,
    }
    if previous_reward is not None:
        details["previous_reward"] = previous_reward
    return reward, details
