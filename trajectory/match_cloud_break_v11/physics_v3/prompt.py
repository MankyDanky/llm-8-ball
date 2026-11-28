"""Compact observations for unrestricted, physics-backed 8-ball shots."""

from __future__ import annotations

from physics_v2.engine import RADIUS, TABLE, legal_targets
from physics_v3.planner import build_hints


SYSTEM_PROMPT = (
    "You are playing competitive 8-ball. Return exactly one JSON object and no prose. "
    "Choose the entire physical cue shot yourself. Aim to win the game: a legal called pot "
    "keeps your turn; a foul gives your opponent ball in hand. The geometry rows are "
    "suggestions, never a menu or a limit on your action."
)


def _shot_schema(task: dict) -> str:
    fields = '"angle_deg":number,"power":number,"side_spin":number,"top_spin":number,"elevation_deg":number'
    if task["placement"] != "none":
        fields += ',"cue_x":number,"cue_y":number'
    if task["phase"] == "break":
        return '{"intent":"break",' + fields + "}"
    return ('{"intent":"pot",' + fields + ',"call_ball":"id","call_pocket":"id"}'
            ' OR {"intent":"safety",' + fields + "}")


def render_prompt(task: dict, *, hint_limit: int = 12) -> str:
    """Show every playable control, exact table state, rules, and optional aims."""
    targets = sorted(legal_targets(task), key=int)
    pockets = "; ".join(
        f"{name}=({pocket.center[0]:.3f},{pocket.center[1]:.3f})"
        for name, pocket in TABLE.pockets.items()
    )
    balls = "; ".join(
        f"{ball['id']}=({ball['x']:.4f},{ball['y']:.4f})"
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
        lines.append(f"Place the cue within the table, behind y={TABLE.l / 4:.4f}, "
                     "at least one ball diameter away from object balls. "
                     "Break is legal after a pot or four distinct object balls hit rails; "
                     "pocketing the 8 legally on break wins.")
    elif task["placement"] == "anywhere":
        lines.append("Ball in hand: choose cue_x and cue_y anywhere within the table, "
                     "at least one ball diameter away from object balls.")
    if task["phase"] == "regular":
        lines.append("For intent=pot, call one legal ball and one pocket: "
                     "lb/lc/lt/rb/rc/rt. Only a clean pot into that exact pocket "
                     "retains your turn. Use intent=safety with no call when you prefer defense. "
                     "Hitting the wrong group first, scratching, or pocketing the 8 early is a foul.")
        hints = build_hints(task, limit=hint_limit)
        if hints:
            lines.append("Direct-pot starting geometry (ball/pocket: ghost aim°, cut°, "
                         "cue distance, object distance, cue lane, object lane; "
                         "clear means no stationary-ball blocker):")
            for hint in hints:
                cue_lane = "clear" if hint["cue_lane_clear"] else "/".join(hint["cue_blockers"])
                object_lane = "clear" if hint["object_lane_clear"] else "/".join(hint["object_blockers"])
                placement = (f"; cue=({hint['cue_x']:.4f},{hint['cue_y']:.4f})"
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
