"""Generate reproducible, collision-free table states for the physics spec."""

import json
import math
import random
from pathlib import Path

from engine import Action, RADIUS, TABLE, simulate, validate_task, valid_cue_position
from pooltool.constants import pocketed


OUT = Path(__file__).with_name("tasks.jsonl")
MARGIN = 0.075


def free(x: float, y: float, balls: list[dict]) -> bool:
    return (MARGIN < x < TABLE.w - MARGIN and MARGIN < y < TABLE.l - MARGIN
            and all(math.hypot(x - b["x"], y - b["y"]) > 2 * RADIUS + 0.012 for b in balls))


def make_task(index: int) -> dict:
    rng = random.Random(8_202_600 + index)
    if index % 10 == 0:
        return make_break(index, rng)
    if index % 10 in {3, 4, 5}:
        return make_post_break(index, rng)
    group = rng.choice(["solids", "stripes"])
    own_ids = list(range(1, 8) if group == "solids" else range(9, 16))
    opponent_ids = list(range(9, 16) if group == "solids" else range(1, 8))
    rng.shuffle(own_ids)
    rng.shuffle(opponent_ids)
    finishing = index % 10 == 9
    target_id = 8 if finishing else own_ids.pop()
    pocket = rng.choice(list(TABLE.pockets.values()))
    balls = []
    for _ in range(200):
        ox = rng.uniform(0.23, TABLE.w - 0.23)
        oy = rng.uniform(0.3, TABLE.l - 0.3)
        vx, vy = pocket.center[0] - ox, pocket.center[1] - oy
        scale = math.hypot(vx, vy)
        ux, uy = vx / scale, vy / scale
        cue_dist = rng.uniform(0.32, 0.65)
        lateral = rng.uniform(-0.06, 0.06)
        cx, cy = ox - ux * cue_dist - uy * lateral, oy - uy * cue_dist + ux * lateral
        if free(ox, oy, balls) and free(cx, cy, [{"x": ox, "y": oy}]):
            balls = [{"id": str(target_id), "x": round(ox, 5), "y": round(oy, 5)},
                     {"id": "cue", "x": round(cx, 5), "y": round(cy, 5)}]
            break
    else:
        raise RuntimeError("Could not place primary shot")

    if not finishing:
        for ball_id in own_ids[:rng.randint(0, 2)]:
            place(rng, balls, str(ball_id))
    for ball_id in opponent_ids[:rng.randint(1, 3)]:
        place(rng, balls, str(ball_id))
    if not finishing:
        place(rng, balls, "8")
    # To make the observation complete, provide all ball identities and positions;
    # absence from this list means already pocketed.
    balls.sort(key=lambda b: (b["id"] != "cue", int(b["id"]) if b["id"] != "cue" else 0))
    task = {"id": index, "phase": "regular", "placement": "anywhere" if index % 10 == 1 else "none",
            "group": "open" if index % 10 == 2 else group, "balls": balls}
    validate_task(task)
    return task


def make_break(index: int, rng: random.Random) -> dict:
    ids = [str(i) for i in range(1, 16) if i != 8]
    rng.shuffle(ids)
    spacing = 2 * RADIUS + 0.0002
    apex_y = TABLE.l * 0.68
    balls = [{"id": "cue", "x": round(TABLE.w / 2, 5), "y": round(TABLE.l * 0.19, 5)}]
    for row in range(5):
        for column in range(row + 1):
            ball_id = "8" if (row, column) == (2, 1) else ids.pop()
            balls.append({"id": ball_id,
                          "x": round(TABLE.w / 2 + (column - row / 2) * spacing, 5),
                          "y": round(apex_y + row * spacing * math.sqrt(3) / 2, 5)})
    task = {"id": index, "phase": "break", "placement": "behind_line", "group": "open", "balls": balls}
    validate_task(task)
    return task


def make_post_break(index: int, rng: random.Random) -> dict:
    task = make_break(index, rng)
    action = Action(rng.uniform(88, 92), rng.uniform(0.78, 1.0), 0, 0, 0,
                    TABLE.w / 2, TABLE.l * 0.19)
    system = simulate(task, action)
    balls = [{"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
              "y": round(float(ball.state.rvw[0][1]), 5)}
             for name, ball in system.balls.items() if ball.state.s != pocketed]
    if not any(b["id"] == "8" for b in balls):
        return make_task(index + 1003) | {"id": index}
    if not any(b["id"] == "cue" for b in balls):
        trial = {"placement": "anywhere", "balls": balls}
        for y in (TABLE.l * 0.25, TABLE.l * 0.35, TABLE.l * 0.5):
            if valid_cue_position(trial, TABLE.w / 2, y):
                balls.append({"id": "cue", "x": round(TABLE.w / 2, 5), "y": round(y, 5)})
                break
        else:
            raise RuntimeError("Could not place scratched cue ball")
    group = rng.choice(["open", "solids", "stripes"])
    state = {"id": index, "phase": "regular", "placement": "none", "group": group, "balls": balls}
    try:
        validate_task(state)
    except ValueError:
        return make_task(index + 1003) | {"id": index}
    return state


def place(rng: random.Random, balls: list[dict], ball_id: str) -> None:
    for _ in range(1000):
        x = rng.uniform(MARGIN, TABLE.w - MARGIN)
        y = rng.uniform(MARGIN, TABLE.l - MARGIN)
        if free(x, y, balls):
            balls.append({"id": ball_id, "x": round(x, 5), "y": round(y, 5)})
            return
    raise RuntimeError(f"Could not place ball {ball_id}")


if __name__ == "__main__":
    with OUT.open("w") as handle:
        for index in range(2000):
            handle.write(json.dumps(make_task(index), separators=(",", ":")) + "\n")
    print(f"Wrote 2000 tasks to {OUT}")
