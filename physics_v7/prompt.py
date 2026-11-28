"""Stored ball precision and exact cue-placement rules for v3 shots.

This observation candidate changes no action, game rule, simulation, or reward.
"""

from __future__ import annotations

from physics_v2.engine import RADIUS, TABLE, legal_targets
from physics_v3.prompt import SYSTEM_PROMPT, _shot_schema
from physics_v7.planner import build_hints


def _placement_rule(task: dict) -> str:
    """Serialize the inequalities enforced by engine.valid_cue_position."""
    min_x = RADIUS
    max_x = TABLE.w - RADIUS
    min_y = RADIUS
    max_y = TABLE.l - RADIUS
    clearance = 2 * RADIUS + 0.001
    limits = (f"{min_x:.6f} < cue_x < {max_x:.6f}; "
              f"{min_y:.6f} < cue_y < {max_y:.6f}; "
              f"distance from every object-ball center >= {clearance:.6f} m")
    if task["placement"] == "behind_line":
        limits += f"; cue_y < {TABLE.l / 4:.6f}"
    return limits


def render_prompt(task: dict, *, hint_limit: int = 12) -> str:
    """Show every control, stored ball positions, rules, and optional aims."""
    targets = sorted(legal_targets(task), key=int)
    pockets = "; ".join(
        f"{name}=({pocket.center[0]:.6f},{pocket.center[1]:.6f})"
        for name, pocket in TABLE.pockets.items()
    )
    balls = "; ".join(
        f"{ball['id']}=({ball['x']:.5f},{ball['y']:.5f})"
        for ball in task["balls"]
    )
    lines = [
        "Choose one physical shot. Required JSON shape: " + _shot_schema(task),
        f"Phase={task['phase']}; your group={task['group']}; cue placement={task['placement']}; "
        f"legal first contacts={','.join(targets)}.",
        "Coordinates are meters: +x right, +y up-table. Angle 0° right, 90° up, "
        "180° left, 270° down; any finite angle is allowed and wraps at 360°.",
        "Power 0..1 maps to cue speed 0.35..6.35 m/s. side_spin -1 right/+1 left; "
        "top_spin -1 draw/+1 follow; side_spin²+top_spin²<=0.9025. "
        "Elevation 0..<90°; 0 is level. Use any legal combination, including banks, "
        "kicks, and safeties. Elevation changes the strike response; this simulator "
        "does not produce airborne jump shots.",
        f"Table width={TABLE.w:.4f}, length={TABLE.l:.4f}, ball radius={RADIUS:.6f}. "
        "Pocket centers: " + pockets,
        "Balls: " + balls,
    ]
    if task["placement"] == "behind_line":
        lines.append("The listed cue position is movable. Legal cue-center placement: "
                     + _placement_rule(task) + ". "
                     "Break is legal after a pot or four distinct object balls hit rails; "
                     "pocketing the 8 legally on break wins.")
    elif task["placement"] == "anywhere":
        lines.append("Ball in hand: the listed cue position is movable. "
                     "Legal cue-center placement: " + _placement_rule(task) + ".")
    if task["phase"] == "regular":
        lines.append("For intent=pot, call one legal ball and one pocket: "
                     "lb/lc/lt/rb/rc/rt. Only a clean pot into that exact pocket "
                     "retains your turn. Use intent=safety with no call when you prefer defense. "
                     "The cue must hit a legal ball first; after that contact, some ball must "
                     "hit a rail or an object ball must be pocketed. Otherwise it is a foul. "
                     "Scratching is a foul. Pocketing the 8 before it is legal, into the "
                     "wrong pocket, or during any foul loses the game. On a regular 8-ball "
                     "shot, call_pocket must match the 8's actual pocket.")
        hints = build_hints(task, limit=hint_limit)
        if hints:
            lines.append("Direct-pot starting geometry (ball/pocket: ghost aim°, cut°, "
                         "cue distance, object distance, cue lane, object lane; "
                         "clear means no stationary-ball blocker):")
            for hint in hints:
                cue_lane = "clear" if hint["cue_lane_clear"] else "/".join(hint["cue_blockers"])
                object_lane = "clear" if hint["object_lane_clear"] else "/".join(hint["object_blockers"])
                placement = (f"; cue=({hint['cue_x']:.6f},{hint['cue_y']:.6f})"
                             if "cue_x" in hint else "")
                lines.append(
                    f"{hint['ball']}/{hint['pocket']}: {hint['ghost_angle_deg']:.2f}°, "
                    f"{hint['cut_deg']:.1f}°, {hint['cue_distance']:.3f}, "
                    f"{hint['object_distance']:.3f}, {cue_lane}, {object_lane}{placement}"
                )
            lines.append("Ghost aims are approximate; adjust angle, power, spin, elevation, "
                         "and cue placement as needed. Other balls/pockets and all real-valued "
                         "controls remain available.")
    return "\n".join(lines)
