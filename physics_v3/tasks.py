"""Deterministic, reachable 8-ball states for train and held-out play.

Every regular table is obtained by playing the same rules and Pooltool physics
used by the browser game. Train and test draw from disjoint rack-seed ranges.
Call ``write_tasks`` before uploading a spec so cloud rollouts only read JSONL.
"""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import RADIUS, TABLE, legal_targets, valid_cue_position, validate_task
from play.server import Game, make_break


RACK_SEED_BASE = 202_600_000
SNAPSHOT_STEPS = (0, 1, 2, 3, 4, 5, 7, 9, 12, 16, 22, 30)
STATES_PER_RACK = len(SNAPSHOT_STEPS)
TASKS_PATH = Path(__file__).with_name("tasks.jsonl")


def _distance_to_segment(px: float, py: float, ax: float, ay: float,
                         bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    norm2 = dx * dx + dy * dy
    t = min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / norm2)) if norm2 else 0.0
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def _shot(game: Game, rng: random.Random) -> dict:
    """Simple geometry policy to produce varied, legal game histories."""
    task = game.task()
    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    if task["phase"] == "break":
        x = TABLE.w * rng.uniform(0.35, 0.65)
        y = TABLE.l * rng.uniform(0.15, 0.23)
        apex_y = TABLE.l * 0.68
        angle = math.degrees(math.atan2(apex_y - y, TABLE.w / 2 - x))
        return {
            "angle_deg": angle + rng.uniform(-1.2, 1.2),
            "power": rng.uniform(0.79, 0.99),
            "side_spin": rng.uniform(-0.12, 0.12),
            "top_spin": rng.uniform(-0.12, 0.12),
            "elevation_deg": 0.0, "cue_x": x, "cue_y": y,
        }

    targets = [b for b in task["balls"] if b["id"] in legal_targets(task)]
    candidates = []
    for target in targets:
        for pocket_id, pocket in TABLE.pockets.items():
            vx = pocket.center[0] - target["x"]
            vy = pocket.center[1] - target["y"]
            pocket_dist = math.hypot(vx, vy)
            if pocket_dist < 2 * RADIUS:
                continue
            ux, uy = vx / pocket_dist, vy / pocket_dist
            ghost_x = target["x"] - 2 * RADIUS * ux
            ghost_y = target["y"] - 2 * RADIUS * uy

            # For ball in hand, put the cue behind the ghost ball when space allows.
            cx, cy = cue["x"], cue["y"]
            if task["placement"] == "anywhere":
                for gap in (0.30, 0.42, 0.20):
                    trial_x, trial_y = ghost_x - gap * ux, ghost_y - gap * uy
                    if valid_cue_position(task, trial_x, trial_y):
                        cx, cy = trial_x, trial_y
                        break
            aim_dist = math.hypot(ghost_x - cx, ghost_y - cy)
            if aim_dist < 2 * RADIUS:
                continue
            to_ball_x = target["x"] - cx
            to_ball_y = target["y"] - cy
            ball_dist = math.hypot(to_ball_x, to_ball_y)
            cut = math.acos(max(-1.0, min(1.0,
                (to_ball_x * ux + to_ball_y * uy) / ball_dist)))
            blockers = 0
            for other in task["balls"]:
                if other["id"] in {"cue", target["id"]}:
                    continue
                if _distance_to_segment(other["x"], other["y"], cx, cy,
                                        ghost_x, ghost_y) < 2.1 * RADIUS:
                    blockers += 1
                if _distance_to_segment(other["x"], other["y"], target["x"],
                                        target["y"], *pocket.center[:2]) < 2.1 * RADIUS:
                    blockers += 1
            quality = (1.5 * cut + 0.5 * pocket_dist + 0.35 * aim_dist +
                       2.5 * blockers + rng.uniform(0, 0.35))
            candidates.append((quality, target["id"], pocket_id, cx, cy,
                               math.degrees(math.atan2(ghost_y - cy, ghost_x - cx)) % 360,
                               pocket_dist + aim_dist))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        # Mostly good attempts, with some weaker layouts and turn transitions.
        chosen = candidates[min(int(rng.expovariate(1.1)), min(4, len(candidates) - 1))]
        _, ball_id, pocket_id, cx, cy, angle, travel = chosen
        action = {
            "angle_deg": (angle + rng.gauss(0, 0.7)) % 360,
            "power": min(0.88, max(0.28, 0.30 + 0.09 * travel + rng.uniform(-0.04, 0.04))),
            "side_spin": rng.uniform(-0.12, 0.12),
            "top_spin": rng.uniform(-0.12, 0.12),
            "elevation_deg": 0.0,
            "call_ball": ball_id, "call_pocket": pocket_id,
        }
    else:
        target = min(targets, key=lambda b: math.hypot(b["x"] - cue["x"],
                                                        b["y"] - cue["y"]))
        cx, cy = cue["x"], cue["y"]
        action = {
            "angle_deg": math.degrees(math.atan2(target["y"] - cy,
                                                  target["x"] - cx)) % 360,
            "power": 0.45, "side_spin": 0.0, "top_spin": 0.0,
            "elevation_deg": 0.0,
        }
    if task["placement"] == "anywhere":
        action.update(cue_x=cx, cue_y=cy)
    return action


def _snapshot(game: Game, *, task_id: int, split: str, rack_seed: int,
              shot_index: int) -> dict:
    result = game.task().copy()
    result["balls"] = [ball.copy() for ball in game.balls]
    result.update(id=task_id, split=split, rack_seed=rack_seed,
                  shot_index=shot_index, turn=game.turn,
                  groups=game.groups.copy())
    validate_task(result)
    assert result["group"] == result["groups"][result["turn"]]
    return result


@lru_cache(maxsize=16)
def _rack_states(rack_number: int, split: str) -> tuple[dict, ...]:
    if split not in {"train", "test"} or rack_number < 0:
        raise ValueError("Invalid split or rack number")
    # Even/odd seed namespaces remain disjoint regardless of dataset size.
    split_bit = 0 if split == "train" else 1
    def seed(episode: int) -> int:
        return 2 * (RACK_SEED_BASE + rack_number * 1000 + episode) + split_bit

    states = []
    game = Game()
    episode = 0
    rng = random.Random(seed(0))
    rack_seed = seed(0)
    game.balls = make_break(rack_seed, random.Random(rack_seed))["balls"]
    for step in range(SNAPSHOT_STEPS[-1] + 1):
        if game.winner is not None:
            episode += 1
            rack_seed = seed(episode)
            game.reset()
            game.balls = make_break(rack_seed, random.Random(rack_seed))["balls"]
        if step in SNAPSHOT_STEPS:
            states.append(_snapshot(game, task_id=-1, split=split,
                                    rack_seed=rack_seed, shot_index=step))
        game.play(json.dumps(_shot(game, rng)), include_animation=False)
    return tuple(states)


def make_task(index: int, split: str = "train") -> dict:
    """Return a reproducible reachable state; indices are local to each split."""
    if index < 0 or split not in {"train", "test"}:
        raise ValueError("Invalid task index or split")
    rack_number, slot = divmod(index, STATES_PER_RACK)
    state = _rack_states(rack_number, split)[slot]
    return {**state, "id": index, "balls": [ball.copy() for ball in state["balls"]],
            "groups": state["groups"].copy()}


def write_tasks(path: str | Path, *, train_count: int, test_count: int) -> None:
    """Materialize states once for the Trajectory image; rollout reads are cheap."""
    path = Path(path)
    with path.open("w") as handle:
        for split, count in (("train", train_count), ("test", test_count)):
            for index in range(count):
                handle.write(json.dumps(make_task(index, split), separators=(",", ":")) + "\n")


def load_task(index: int, split: str, path: str | Path = TASKS_PATH) -> dict:
    """Read one precomputed task, avoiding simulator work inside a rollout."""
    with Path(path).open() as handle:
        for line in handle:
            data = json.loads(line)
            if data["split"] == split and data["id"] == index:
                return data
    raise KeyError((split, index))
