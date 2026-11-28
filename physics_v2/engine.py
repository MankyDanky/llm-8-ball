"""Physics-backed shot state, action validation, and grading.

Pooltool supplies event-based cue/ball, ball/ball, cushion, and pocket physics.
The rules and reward here are explicit benchmark choices, not GamePigeon internals.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pooltool as pt
from pooltool.constants import pocketed


TASKS = Path(__file__).with_name("tasks.jsonl")
TABLE = pt.Table.default()
RADIUS = 0.028575
SYSTEM_PROMPT = ("Return one JSON shot. angle_deg and power are required numeric fields. "
                 "Include side_spin, top_spin, and elevation_deg. Include cue_x and cue_y "
                 "for ball in hand and call_ball and call_pocket on regular shots. "
                 "Never omit angle_deg.")


@dataclass(frozen=True)
class Action:
    angle_deg: float
    power: float
    side_spin: float
    top_spin: float
    elevation_deg: float = 0.0
    cue_x: float | None = None
    cue_y: float | None = None
    call_ball: str | None = None
    call_pocket: str | None = None

    @classmethod
    def parse(cls, raw: str, task: dict) -> "Action":
        text = raw.strip()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            # Some capable models explain their aim before giving the JSON shot.
            # Use the final complete shot object rather than scoring prose as a miss.
            decoder = json.JSONDecoder()
            candidates = []
            for offset, char in enumerate(text):
                if char != "{":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(text[offset:])
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict) and {"angle_deg", "power"} <= candidate.keys():
                    candidates.append(candidate)
            if not candidates:
                raise ValueError("No complete JSON shot found") from None
            obj = candidates[-1]
        if not isinstance(obj, dict):
            raise ValueError("Shot must be a JSON object")
        values = [obj[key] for key in ("angle_deg", "power")]
        values += [obj.get(key, 0.0) for key in ("side_spin", "top_spin", "elevation_deg")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
               not math.isfinite(value) for value in values):
            raise ValueError("Shot fields must be finite numbers")
        angle, power, side, top, elevation = map(float, values)
        if not (0 <= power <= 1 and 0 <= elevation < 90):
            raise ValueError("Shot field out of range")
        if side * side + top * top > 0.9025:
            raise ValueError("Cue contact offset must be within radius 0.95")
        placement = task["placement"]
        has_cue = "cue_x" in obj or "cue_y" in obj
        if placement == "none":
            has_cue = False  # Extra placement values cannot move a fixed cue ball.
        cue_x = float(obj["cue_x"]) if has_cue and "cue_x" in obj else None
        cue_y = float(obj["cue_y"]) if has_cue and "cue_y" in obj else None
        if placement != "none" and (cue_x is None or cue_y is None):
            cue = next(b for b in task["balls"] if b["id"] == "cue")
            cue_x, cue_y = cue["x"], cue["y"]
            has_cue = True
        if has_cue and (not all(math.isfinite(v) for v in (cue_x, cue_y)) or
                        not valid_cue_position(task, cue_x, cue_y)):
            raise ValueError("Illegal cue ball placement")
        called = "call_ball" in obj or "call_pocket" in obj
        ball = str(obj["call_ball"]) if "call_ball" in obj else None
        pocket = obj.get("call_pocket")
        if task["phase"] == "break" or ball not in legal_targets(task) or pocket not in TABLE.pockets:
            ball, pocket = None, None  # Invalid/missing calls score as an uncalled safety.
        return cls(angle % 360, power, side, top, elevation, cue_x, cue_y, ball, pocket)


def load_task(index: int) -> dict:
    with TASKS.open() as handle:
        for line in handle:
            task = json.loads(line)
            if task["id"] == index:
                return task
    raise KeyError(index)


def validate_task(task: dict) -> None:
    ids = [ball["id"] for ball in task["balls"]]
    if len(ids) != len(set(ids)) or "cue" not in ids or "8" not in ids:
        raise ValueError("Task requires unique balls, including cue and 8")
    if task["group"] not in {"solids", "stripes", "open"}:
        raise ValueError("Invalid group")
    if task["phase"] not in {"break", "regular"} or task["placement"] not in {"none", "anywhere", "behind_line"}:
        raise ValueError("Invalid phase or placement")
    if task["phase"] == "break" and (task["group"] != "open" or task["placement"] != "behind_line"):
        raise ValueError("Break must start with an open table and cue placement behind line")
    for ball in task["balls"]:
        # Pocket jaws allow non-pocketed ball centers beyond the cloth rectangle.
        if not (-0.08 < ball["x"] < TABLE.w + 0.08 and
                -0.08 < ball["y"] < TABLE.l + 0.08):
            raise ValueError("Ball outside playable table")
    for i, left in enumerate(task["balls"]):
        for right in task["balls"][i + 1:]:
            if math.hypot(left["x"] - right["x"], left["y"] - right["y"]) < 2 * RADIUS - 0.0001:
                raise ValueError("Overlapping balls")


def legal_targets(task: dict) -> set[str]:
    present = {ball["id"] for ball in task["balls"]}
    if task["group"] == "open":
        non_eight = present & {str(i) for i in range(1, 16) if i != 8}
        return non_eight or ({"8"} if "8" in present else set())
    own = {str(i) for i in (range(1, 8) if task["group"] == "solids" else range(9, 16))}
    return (own & present) or ({"8"} if "8" in present else set())


def valid_cue_position(task: dict, x: float, y: float) -> bool:
    if not (RADIUS < x < TABLE.w - RADIUS and RADIUS < y < TABLE.l - RADIUS):
        return False
    if task["placement"] == "behind_line" and y >= TABLE.l / 4:
        return False
    return all(math.hypot(x - b["x"], y - b["y"]) >= 2 * RADIUS + 0.001
               for b in task["balls"] if b["id"] != "cue")


def render_prompt(task: dict) -> str:
    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    bearings = []
    for ball in task["balls"]:
        if ball["id"] in legal_targets(task):
            angle = math.degrees(math.atan2(ball["y"] - cue["y"], ball["x"] - cue["x"])) % 360
            bearings.append(f"{ball['id']}={angle:.1f}°")
    lines = [
        "You are playing 8-ball. Choose one physical shot to pot a legal ball and leave good cue-ball position.",
        "Return JSON only. Example: " + (
            '{"angle_deg":90,"power":0.9,"side_spin":0,"top_spin":0,"elevation_deg":0,"cue_x":0.4953,"cue_y":0.3764}'
            if task["phase"] == "break" else
            '{"angle_deg":119.5,"power":0.55,"side_spin":0,"top_spin":0,"elevation_deg":0,"call_ball":"1","call_pocket":"lt"}'
        ) + ".",
        "Only use cue_x/cue_y when placing the cue. On regular shots call_ball is a string ID and call_pocket is one of lb, lc, lt, rb, rc, rt.",
        "Angle: 0 degrees points right (+x), 90 up-table (+y), 180 left, 270 down-table.",
        "Power is 0 to 1. Side spin: -1 right, +1 left. Top spin: -1 draw, +1 follow.",
        "The side/top spin contact point must lie within radius 0.95 of cue-ball center.",
        "Elevation is 0 to less than 90 degrees; zero is level. Power is 0 to 1 and maps to 0.35 to 6.35 m/s cue speed.",
        f"Table: {TABLE.w:.4f} m wide x {TABLE.l:.4f} m long; ball radius {RADIUS:.6f} m.",
        "Pocket centers (x,y): " + ", ".join(
            f"{key}=({p.center[0]:.3f},{p.center[1]:.3f})" for key, p in TABLE.pockets.items()
        ),
        f"Phase: {task['phase']}; group: {task['group']}; cue placement: {task['placement']}. Legal first-contact balls: {', '.join(sorted(legal_targets(task)))}.",
        "Center-to-center bearings (a useful starting aim, not always the potting angle): " + ", ".join(bearings),
        "Balls (id,x,y in meters): " + "; ".join(
            f"{b['id']} ({b['x']:.4f},{b['y']:.4f})" for b in task["balls"]
        ),
    ]
    if task["placement"] == "behind_line":
        lines.append(f"Choose cue_x/cue_y, with cue_y < {TABLE.l / 4:.4f} m, away from all object balls.")
        lines.append("Break rule in this game: pot a ball or send four object balls to rails; a legal 8-ball on the break wins.")
    elif task["placement"] == "anywhere":
        lines.append("Choose cue_x/cue_y anywhere on the playable table away from all object balls.")
    if task["phase"] == "regular":
        lines.append("Call one legal ball and one pocket by ID. A legal safety is allowed, but a called pot scores more.")
    return "\n".join(lines)


def simulate(task: dict, action: Action) -> pt.System:
    validate_task(task)
    balls = {b["id"]: pt.Ball.create(b["id"], xy=(b["x"], b["y"])) for b in task["balls"]}
    if action.cue_x is not None:
        balls["cue"] = pt.Ball.create("cue", xy=(action.cue_x, action.cue_y))
    system = pt.System(table=TABLE, balls=balls, cue=pt.Cue(cue_ball_id="cue"))
    system.cue.set_state(
        V0=0.35 + 6.0 * action.power,
        phi=action.angle_deg,
        theta=action.elevation_deg,
        a=action.side_spin,
        b=action.top_spin,
    )
    pt.simulate(system, inplace=True, max_events=5000)
    return system


def score(task: dict, action: Action, system: pt.System | None = None) -> tuple[float, dict]:
    if system is None:
        system = simulate(task, action)
    event_names = [event.event_type.value for event in system.events]
    first_hit = None
    first_time = None
    pocket_events = []
    for event in system.events:
        if event.event_type.value == "ball_pocket":
            pocket_events.append(tuple(event.ids))
        if event.event_type.value == "ball_ball":
            names = [agent.id for agent in event.agents]
            if "cue" in names and first_hit is None:
                first_hit = next(name for name in names if name != "cue")
                first_time = event.time
    pocketed_ids = {name for name, ball in system.balls.items() if ball.state.s == pocketed}
    legal = legal_targets(task)
    scratched = "cue" in pocketed_ids
    early_eight = "8" in pocketed_ids and "8" not in legal and task["phase"] != "break"
    wrong_first = first_hit not in legal
    rail_events = {"ball_linear_cushion", "ball_circular_cushion"}
    rail_after = first_time is not None and any(
        event.event_type.value in rail_events and event.time > first_time for event in system.events
    )
    if task["phase"] == "break":
        object_rails = {event.ids[0] for event in system.events
                        if event.event_type.value in rail_events and event.ids[0] != "cue"}
        foul = scratched or early_eight or (not pocketed_ids - {"cue"} and len(object_rails) < 4)
    else:
        foul = scratched or early_eight or wrong_first or not (rail_after or pocketed_ids - {"cue"})
        if "8" in pocketed_ids and ("8", action.call_pocket) not in pocket_events:
            foul = True
    called_pot = (action.call_ball, action.call_pocket) in pocket_events

    # A measured alignment component gives continuous signal even before the
    # policy can make narrow shots. Pocket and legality still dominate.
    cue = next(b for b in task["balls"] if b["id"] == "cue").copy()
    if action.cue_x is not None:
        cue["x"], cue["y"] = action.cue_x, action.cue_y
    dx, dy = math.cos(math.radians(action.angle_deg)), math.sin(math.radians(action.angle_deg))
    alignment = 0.0
    direction = 0.0
    for b in task["balls"]:
        if b["id"] not in legal:
            continue
        vx, vy = b["x"] - cue["x"], b["y"] - cue["y"]
        bearing = math.atan2(vy, vx)
        difference = abs(math.atan2(math.sin(math.radians(action.angle_deg) - bearing),
                                    math.cos(math.radians(action.angle_deg) - bearing)))
        direction = max(direction, 1.0 - difference / math.pi)
        along = vx * dx + vy * dy
        if along > 0:
            miss = abs(vx * dy - vy * dx)
            alignment = max(alignment, math.exp(-0.5 * (miss / (3 * RADIUS)) ** 2))

    own_pots = len(pocketed_ids & legal)
    if foul:
        # Preserve a small, broad aiming signal for an otherwise empty shot.
        # Scratches and an early 8 remain zero because they are terminal errors.
        reward = (0.08 * direction + 0.08 * alignment) if first_hit is None and not scratched else 0.0
    elif "8" in pocketed_ids:
        reward = 1.0
    elif task["phase"] == "break":
        reward = min(0.9, 0.25 + 0.12 * min(4, len(pocketed_ids - {"cue"})) +
                     0.03 * min(4, len(object_rails)))
    else:
        # Legal collision, pocketing, and cue position after the shot.
        cue_final = system.balls["cue"].state.rvw[0]
        remaining = [system.balls[name] for name in legal if name in system.balls
                     and system.balls[name].state.s != pocketed]
        position = 0.0
        if remaining:
            nearest = min(math.hypot(ball.state.rvw[0][0] - cue_final[0],
                                     ball.state.rvw[0][1] - cue_final[1]) for ball in remaining)
            position = max(0.0, 1.0 - nearest / TABLE.l)
        reward = min(0.95, 0.20 + 0.5 * int(called_pot) + 0.08 * min(2, own_pots) + 0.12 * position)
    details = {
        "first_hit": first_hit, "pocketed": sorted(pocketed_ids),
        "foul": bool(foul), "scratch": scratched, "rail_after_contact": rail_after,
        "called_pot": called_pot, "pocket_events": pocket_events, "event_count": len(event_names),
        "cue_final": [round(float(x), 5) for x in system.balls["cue"].state.rvw[0][:2]],
    }
    return float(round(reward, 6)), details
