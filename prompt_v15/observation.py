"""Compact pool observation; no changes to the shot parser or playable game.

The observation contains the same public game state and every v3 shot control as
league-v4/prompt-v14. It keeps all v3 geometry hints and all v14 checked shot
examples, while naming their geometric limitations more precisely.
"""

from __future__ import annotations

from physics_v2.engine import RADIUS, TABLE, legal_targets
from physics_v3.planner import build_hints
from prompt_v14.advisory import DEFAULT_SIMULATIONS, render_advice


SYSTEM_PROMPT = (
    "Play 8-ball to win. Output exactly one JSON shot and no prose. You control "
    "the full physical shot; geometry hints and checked examples are optional. "
    "A foul gives the opponent ball in hand."
)


def _group_summary(groups: tuple[str, str] | list[str], turn: int,
                   task: dict) -> str:
    present = {ball["id"] for ball in task["balls"]}
    solids = len(present & {str(i) for i in range(1, 8)})
    stripes = len(present & {str(i) for i in range(9, 16)})
    own, other = groups[turn], groups[1 - turn]
    if own == "open":
        return (f"you=open, foe=open; remaining solids={solids}, "
                f"stripes={stripes}; first clean called non-8 pot assigns groups")
    own_left = solids if own == "solids" else stripes
    other_left = stripes if own == "solids" else solids
    return (f"you={own} ({own_left} left), foe={other} "
            f"({other_left} left)")


def _shot_shape(task: dict) -> str:
    physical = ('"angle_deg":n,"power":n,"side_spin":n,'
                '"top_spin":n,"elevation_deg":n')
    place = ',"cue_x":n,"cue_y":n' if task["placement"] != "none" else ""
    if task["phase"] == "break":
        return '{"intent":"break",' + physical + place + "}"
    core = physical + place
    return ('{"intent":"pot",' + core +
            ',"call_ball":"id","call_pocket":"id"} OR '
            '{"intent":"safety",' + core + "}")


def _hint_lines(task: dict, hint_limit: int) -> list[str]:
    hints = build_hints(task, limit=hint_limit)
    if not hints:
        return []
    lines = [
        "Hints (geometry, not simulated pots): columns ball/pocket, aim_deg, "
        "cut_deg, cue_dist_m, object_dist_m, cue_blockers, object_blockers, "
        "ghost_inset, optional cue_xy. '-' means no stationary-ball blocker; "
        "ghost=out or cut>90 makes a simple direct pot doubtful. Hints do not "
        "limit your shot."
    ]
    for hint in hints:
        cue_lane = ",".join(hint["cue_blockers"]) or "-"
        object_lane = ",".join(hint["object_blockers"]) or "-"
        ghost = "in" if hint["ghost_reachable"] else "out"
        row = (f"{hint['ball']}/{hint['pocket']} "
               f"{hint['ghost_angle_deg']:.2f} {hint['cut_deg']:.1f} "
               f"{hint['cue_distance']:.3f} {hint['object_distance']:.3f} "
               f"{cue_lane} {object_lane} ghost={ghost}")
        if hint["cut_deg"] > 90:
            row += " cut>90"
        if "cue_x" in hint:
            row += f" cue=({hint['cue_x']:.4f},{hint['cue_y']:.4f})"
        lines.append(row)
    return lines


def render_public_state(task: dict, shot_number: int,
                        groups: tuple[str, str] | list[str], turn: int,
                        *, hint_limit: int = 12) -> str:
    """Serialize only actor-visible game state and optional unfiltered hints."""
    if shot_number < 0 or turn not in (0, 1) or len(groups) != 2:
        raise ValueError("Invalid game header")
    if task["group"] != groups[turn]:
        raise ValueError("Task group disagrees with the current player")
    targets = ",".join(sorted(legal_targets(task), key=int))
    pockets = "; ".join(
        f"{name}=({p.center[0]:.3f},{p.center[1]:.3f})"
        for name, p in TABLE.pockets.items()
    )
    # str() preserves the public coordinate precision in the source task; the
    # earlier league prompt rounded game coordinates down to four decimals.
    balls = "; ".join(
        f"{ball['id']}=({ball['x']},{ball['y']})" for ball in task["balls"]
    )
    lines = [
        (f"Shot {shot_number + 1}; player {turn + 1}; "
         f"{_group_summary(groups, turn, task)}."),
        (f"State phase={task['phase']}; cue placement={task['placement']}; "
         f"target IDs={targets}."),
        "JSON shot template (replace n with a finite number and id with a listed ID): "
        + _shot_shape(task),
        ("Controls: angle any finite degrees mod 360 (0 right, 90 up, 180 left, "
         "270 down); power 0..1 gives cue speed 0.35..6.35 m/s; side_spin "
         "negative=right/positive=left; top_spin negative=draw/positive=follow; "
         "side_spin²+top_spin²<=0.9025; elevation_deg 0..<90 changes strike "
         "but does not jump balls."),
        (f"Table meters: width={TABLE.w:.4f}, length={TABLE.l:.4f}, "
         f"ball radius={RADIUS:.6f}; +x right, +y up. Pockets: {pockets}"),
        "Balls id=(x,y): " + balls,
    ]
    if task["placement"] != "none":
        lines.append(
            f"Cue center: {RADIUS:.6f}<x<{TABLE.w - RADIUS:.6f}, "
            f"{RADIUS:.6f}<y<{TABLE.l - RADIUS:.6f}; center distance to each "
            f"object ball >= {2 * RADIUS + 0.001:.6f} m."
        )
        if task["placement"] == "behind_line":
            lines.append(f"On break, cue_y<{TABLE.l / 4:.4f} m.")
    if task["phase"] == "break":
        lines.append(
            "Break: first contact unrestricted; legal if an object ball pots or "
            "four distinct object balls hit rails, without a scratch. A clean 8 "
            "pot wins; a foul with the 8 loses. Target IDs above are current "
            "non-8 balls; break foul checking does not require one first."
        )
    else:
        lines.append(
            "Regular shot: hit a target ID first, then a ball must hit a rail "
            "or an object ball must pot. Scratch, wrong first hit, or early 8 "
            "is a foul. Pot intent calls a target ball and exact pocket; only "
            "a clean called pot keeps the turn. Safety has no call. When your "
            "group is cleared, call the 8 and its pocket; pocketing the 8 in "
            "another pocket or with a foul loses."
        )
        lines.extend(_hint_lines(task, hint_limit))
    return "\n".join(lines)


def observation(game: object, shot_number: int,
                *, max_simulations: int = DEFAULT_SIMULATIONS,
                hint_limit: int = 12) -> str:
    """Serialize the current game plus the same v14 checked public-table advice."""
    task = game.task()
    base = render_public_state(task, shot_number, game.groups, game.turn,
                               hint_limit=hint_limit)
    if task["phase"] == "break" or max_simulations == 0:
        return base
    advice = render_advice(task, max_simulations=max_simulations)
    return base + ("\n" + advice if advice else "")
