"""Canonical, compact observations with the complete v3 physical shot schema."""

from __future__ import annotations

from physics_v2.engine import RADIUS, TABLE, legal_targets
from physics_v3.prompt import SYSTEM_PROMPT, _shot_schema
from physics_v5.planner import build_hints


def render_prompt(task: dict, *, hint_limit: int = 6) -> str:
    """Describe every playable control and all balls; hints remain optional."""
    targets = sorted(legal_targets(task), key=int)
    pockets = "; ".join(
        f"{name}=({pocket.center[0]:.3f},{pocket.center[1]:.3f})"
        for name, pocket in TABLE.pockets.items()
    )
    ordered_balls = sorted(task["balls"], key=lambda ball:
                           (-1 if ball["id"] == "cue" else int(ball["id"])))
    balls = "; ".join(
        f"{ball['id']}=({ball['x']:.4f},{ball['y']:.4f})"
        for ball in ordered_balls
    )
    lines = [
        "Choose one physical shot. Required JSON shape: " + _shot_schema(task),
        f"Phase={task['phase']}; your group={task['group']}; cue placement={task['placement']}; "
        f"legal first contacts={','.join(targets)}.",
        "Coordinates are meters: +x right, +y up-table. Angle 0° right, 90° up, "
        "180° left, 270° down; any finite angle is allowed and wraps at 360°.",
        "Power 0..1 maps to cue speed 0.35..6.35 m/s. side_spin -1 right/+1 left; "
        "top_spin -1 draw/+1 follow; side_spin²+top_spin²<=0.9025. "
        "Elevation 0..<90°; 0 is level. Banks, kicks and safeties are legal. "
        "Elevation changes the strike response; airborne jumps are not simulated.",
        f"Table width={TABLE.w:.4f}, length={TABLE.l:.4f}, ball radius={RADIUS:.6f}. "
        "Pocket centers: " + pockets,
        "Balls (cue first, then numeric ID): " + balls,
    ]
    if task["placement"] == "behind_line":
        lines.append(f"Place the cue behind y={TABLE.l / 4:.4f} inside the table, "
                     "at least one ball diameter away from object balls. "
                     "Break is legal after a pot or four distinct object balls hit rails; "
                     "pocketing the 8 legally on break wins.")
    elif task["placement"] == "anywhere":
        lines.append("Ball in hand: the listed cue position is a movable starting location. "
                     "Choose cue_x and cue_y anywhere legal inside the table, at least "
                     "one ball diameter away from object balls.")
    if task["phase"] == "regular":
        lines.append("For intent=pot, call one legal ball and one pocket: "
                     "lb/lc/lt/rb/rc/rt. Only a clean pot into that exact pocket "
                     "retains your turn. Use intent=safety with no call for defense. "
                     "Hitting the wrong group first, scratching, or pocketing the 8 early is a foul.")
        hints = build_hints(task, limit=hint_limit)
        if hints:
            lines.append("Approximate direct-contact geometry (ball/pocket: ghost aim°, "
                         "cut°, cue distance, object distance, cue lane, object lane; "
                         "all shown lanes are clear of stationary balls):")
            for hint in hints:
                cue_lane = "clear" if hint["cue_lane_clear"] else "/".join(hint["cue_blockers"])
                object_lane = "clear" if hint["object_lane_clear"] else "/".join(hint["object_blockers"])
                placement = (f"; cue=({hint['cue_x']:.4f},{hint['cue_y']:.4f})"
                             if "cue_x" in hint else "")
                lines.append(
                    f"{hint['ball']}/{hint['pocket']}: {hint['ghost_angle_deg']:.2f}°, "
                    f"{hint['cut_deg']:.2f}°, {hint['cue_distance']:.3f}, "
                    f"{hint['object_distance']:.3f}, {cue_lane}, {object_lane}{placement}"
                )
            lines.append("Ghost aims are approximate. You may choose any legal real-valued "
                         "angle, power, spin, elevation, cue position, ball or pocket; "
                         "the hints are never an action menu.")
        else:
            lines.append("No unobstructed direct-pot hint is available from this position. "
                         "You may still choose any legal bank, kick, safety, or other "
                         "physical shot using the full controls above.")
    return "\n".join(lines)
