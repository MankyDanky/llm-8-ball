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


@dataclass(frozen=True)
class Action:
    angle_deg: float
    power: float
    side_spin: float
    top_spin: float

    @classmethod
    def parse(cls, raw: str) -> "Action":
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("Shot must be a JSON object")
        values = [obj[key] for key in ("angle_deg", "power", "side_spin", "top_spin")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
               not math.isfinite(value) for value in values):
            raise ValueError("Shot fields must be finite numbers")
        angle, power, side, top = map(float, values)
        if not (0 <= angle < 360 and 0 <= power <= 1 and -1 <= side <= 1 and -1 <= top <= 1):
            raise ValueError("Shot field out of range")
        if side * side + top * top > 0.9025:
            raise ValueError("Cue contact offset must be within radius 0.95")
        return cls(angle, power, side, top)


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
    if task["group"] not in {"solids", "stripes"}:
        raise ValueError("Invalid group")
    for ball in task["balls"]:
        if not (RADIUS < ball["x"] < TABLE.w - RADIUS and
                RADIUS < ball["y"] < TABLE.l - RADIUS):
            raise ValueError("Ball outside playable table")
    for i, left in enumerate(task["balls"]):
        for right in task["balls"][i + 1:]:
            if math.hypot(left["x"] - right["x"], left["y"] - right["y"]) < 2 * RADIUS + 0.002:
                raise ValueError("Overlapping balls")


def legal_targets(task: dict) -> set[str]:
    own = {str(i) for i in (range(1, 8) if task["group"] == "solids" else range(9, 16))}
    present = {ball["id"] for ball in task["balls"]}
    return (own & present) or {"8"}


def render_prompt(task: dict) -> str:
    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    bearings = []
    for ball in task["balls"]:
        if ball["id"] in legal_targets(task):
            angle = math.degrees(math.atan2(ball["y"] - cue["y"], ball["x"] - cue["x"])) % 360
            bearings.append(f"{ball['id']}={angle:.1f}°")
    lines = [
        "You are playing 8-ball. Choose one physical shot to pot a legal ball and leave good cue-ball position.",
        "Return only JSON: {\"angle_deg\": number, \"power\": number, \"side_spin\": number, \"top_spin\": number}.",
        "Angle: 0 degrees points right (+x), 90 up-table (+y), 180 left, 270 down-table.",
        "Power is 0 to 1. Side spin: -1 right, +1 left. Top spin: -1 draw, +1 follow.",
        "The side/top spin contact point must lie within radius 0.95 of cue-ball center.",
        f"Table: {TABLE.w:.4f} m wide x {TABLE.l:.4f} m long; ball radius {RADIUS:.6f} m.",
        "Pocket centers (x,y): " + ", ".join(
            f"{key}=({p.center[0]:.3f},{p.center[1]:.3f})" for key, p in TABLE.pockets.items()
        ),
        f"Your group: {task['group']}. Legal first-contact balls: {', '.join(sorted(legal_targets(task)))}.",
        "Center-to-center bearings (a useful starting aim, not always the potting angle): " + ", ".join(bearings),
        "Balls (id,x,y in meters): " + "; ".join(
            f"{b['id']} ({b['x']:.4f},{b['y']:.4f})" for b in task["balls"]
        ),
    ]
    return "\n".join(lines)


def simulate(task: dict, action: Action) -> pt.System:
    validate_task(task)
    balls = {b["id"]: pt.Ball.create(b["id"], xy=(b["x"], b["y"])) for b in task["balls"]}
    system = pt.System(table=TABLE, balls=balls, cue=pt.Cue(cue_ball_id="cue"))
    system.cue.set_state(
        V0=0.35 + 6.0 * action.power,
        phi=action.angle_deg,
        theta=0.0,
        a=action.side_spin,
        b=action.top_spin,
    )
    pt.simulate(system, inplace=True, max_events=500)
    return system


def score(task: dict, action: Action) -> tuple[float, dict]:
    system = simulate(task, action)
    event_names = [event.event_type.value for event in system.events]
    first_hit = None
    for event in system.events:
        if event.event_type.value == "ball_ball":
            names = [agent.id for agent in event.agents]
            if "cue" in names:
                first_hit = next(name for name in names if name != "cue")
                break
    pocketed_ids = {name for name, ball in system.balls.items() if ball.state.s == pocketed}
    legal = legal_targets(task)
    scratched = "cue" in pocketed_ids
    early_eight = "8" in pocketed_ids and "8" not in legal
    wrong_first = first_hit not in legal
    wrong_pocket = any(name not in legal and name not in {"cue", "8"} for name in pocketed_ids)
    foul = scratched or early_eight or wrong_first or wrong_pocket

    # A measured alignment component gives continuous signal even before the
    # policy can make narrow shots. Pocket and legality still dominate.
    cue = next(b for b in task["balls"] if b["id"] == "cue")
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
        reward = min(0.95, 0.10 + 0.20 * alignment + 0.55 * min(1, own_pots) + 0.10 * position)
    details = {
        "first_hit": first_hit, "pocketed": sorted(pocketed_ids),
        "foul": foul, "scratch": scratched, "event_count": len(event_names),
        "cue_final": [round(float(x), 5) for x in system.balls["cue"].state.rvw[0][:2]],
    }
    return float(round(reward, 6)), details
