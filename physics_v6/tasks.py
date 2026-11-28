"""Build balanced, reachable train/test tables from deterministic full games.

The v4 regular train states are reusable history snapshots. Additional states
come from games that start at distinct, slightly varied legal racks and run
through the exact playable Game.play transition. The new test seed namespace
never overlaps v2/v3/v4 or league/match held-out rack seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from physics_v2.engine import legal_targets, validate_task
from physics_v3.planner import build_hints
from physics_v3.tasks import _shot
from physics_v6.rack import make_varied_break
from play.server import Game


TASKS_PATH = Path(__file__).with_name("tasks.jsonl")
V4_PATH = Path(__file__).resolve().parents[1] / "physics_v4" / "tasks.jsonl"
TRAIN_SEED_BASE = 600_000_000
TEST_SEED_BASE = 700_000_000
MAX_SHOTS_PER_GAME = 60

TRAIN_TARGETS = {
    "broad_open": 3000, "broad_solids": 3000, "broad_stripes": 3000,
    "eight_solids": 2000, "eight_stripes": 2000,
    "last1_solids": 1000, "last1_stripes": 1000,
    "last2_solids": 1000, "last2_stripes": 1000,
    "bih_open": 1000, "bih_solids": 1000, "bih_stripes": 1000,
    "hard_no_clear": 500, "hard_cut": 2500,
    "break": 1000,
}
TEST_TARGETS = {
    "broad_open": 100, "broad_solids": 100, "broad_stripes": 100,
    "eight_solids": 100, "eight_stripes": 100,
    "last1_solids": 50, "last1_stripes": 50,
    "last2_solids": 50, "last2_stripes": 50,
    "bih_open": 66, "bih_solids": 67, "bih_stripes": 67,
    "hard_no_clear": 40, "hard_cut": 160,
    "break": 100,
}


def stratum(task: dict) -> str:
    """Assign one exclusive curriculum category from the actual game state."""
    if task["phase"] == "break":
        return "break"
    group = task["group"]
    if group != "open":
        own = set(map(str, range(1, 8) if group == "solids" else range(9, 16)))
        own_remaining = len(own & {ball["id"] for ball in task["balls"]})
        if own_remaining == 0:
            return f"eight_{group}"
        if own_remaining in (1, 2):
            return f"last{own_remaining}_{group}"
    if task["placement"] == "anywhere":
        return f"bih_{group}"
    hints = build_hints(task, limit=100)
    clear = [hint for hint in hints if hint["ghost_reachable"] and
             hint["cue_lane_clear"] and hint["object_lane_clear"]]
    if not clear:
        return "hard_no_clear"
    if not any(hint["cut_deg"] <= 45 for hint in clear):
        return "hard_cut"
    return f"broad_{group}"


def state_fingerprint(task: dict) -> str:
    canonical = (task["phase"], task["placement"], task["group"],
                 sorted((b["id"], b["x"], b["y"]) for b in task["balls"]))
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()


def physical_geometry(task: dict) -> tuple:
    return (task["phase"], task["placement"],
            tuple(sorted((b["x"], b["y"]) for b in task["balls"])))


def _snapshot(game: Game, seed: int, shot_index: int) -> dict:
    task = game.task()
    return {"phase": task["phase"], "placement": task["placement"],
            "group": task["group"], "balls": [b.copy() for b in task["balls"]],
            "rack_seed": seed, "shot_index": shot_index,
            "turn": game.turn, "groups": game.groups.copy(), "origin": "varied_rack"}


def game_states(seed: int, *, max_shots: int = MAX_SHOTS_PER_GAME):
    """Yield every pre-shot position in one seeded, physically simulated game."""
    game = Game()
    game.balls = make_varied_break(seed)["balls"]
    rng = random.Random(seed)
    for shot_index in range(max_shots + 1):
        if game.winner is not None:
            break
        state = _snapshot(game, seed, shot_index)
        try:
            validate_task(state)
        except ValueError:
            # Rare Pooltool jaw/cushion outcomes can settle a ball just beyond
            # the playable bounds. Such a table cannot enter the curriculum.
            break
        yield state
        if shot_index < max_shots:
            try:
                game.play(json.dumps(_shot(game, rng)), include_animation=False)
            except (AssertionError, ValueError):
                # Pooltool's compliant cushion solver can assert on a rare
                # near-tangent contact; the generator can also occasionally
                # propose an invalid shot. Keep only reached, valid states.
                break


def _legacy_train():
    with V4_PATH.open() as handle:
        for line in handle:
            state = json.loads(line)
            if state["split"] == "train" and state["phase"] != "break":
                yield {**state, "origin": "v4_game_history"}


def _rows(split: str, targets: dict[str, int], *, legacy: bool,
          max_episodes: int, progress_every: int = 500):
    selected: dict[str, list[dict]] = {key: [] for key in targets}
    seen_states: set[str] = set()
    seen_geometry: set[tuple] = set()
    if legacy:
        for state in _legacy_train():
            category = stratum(state)
            if category not in targets or len(selected[category]) >= targets[category]:
                continue
            selected[category].append(state)
            seen_states.add(state_fingerprint(state))
            seen_geometry.add(physical_geometry(state))
    base = TRAIN_SEED_BASE if split == "train" else TEST_SEED_BASE
    started = time.monotonic()
    for episode in range(max_episodes):
        if all(len(selected[key]) >= count for key, count in targets.items()):
            break
        seed = base + episode
        for state in game_states(seed):
            category = stratum(state)
            if category not in targets or len(selected[category]) >= targets[category]:
                continue
            fingerprint, geometry = state_fingerprint(state), physical_geometry(state)
            if fingerprint in seen_states or geometry in seen_geometry:
                continue
            selected[category].append(state)
            seen_states.add(fingerprint)
            seen_geometry.add(geometry)
        if progress_every and (episode + 1) % progress_every == 0:
            missing = {key: targets[key] - len(rows) for key, rows in selected.items()
                       if len(rows) < targets[key]}
            print(f"{split}: {episode + 1} games, {sum(map(len, selected.values()))}/"
                  f"{sum(targets.values())} states, missing={missing}, "
                  f"elapsed={time.monotonic()-started:.0f}s", flush=True)
    else:
        missing = {key: targets[key] - len(rows) for key, rows in selected.items()
                   if len(rows) < targets[key]}
        if missing:
            raise RuntimeError(f"{split} quotas unmet after {max_episodes} games: {missing}")
    rows = []
    # Interleave strata so the file remains balanced even if a trainer iterates
    # contiguous task IDs rather than randomizing the split.
    for rank in range(max(map(len, selected.values()))):
        for category in targets:
            if rank < len(selected[category]):
                state = selected[category][rank]
                rows.append({**state, "id": len(rows), "split": split,
                             "scenario": category})
    return rows


def write_tasks(path: str | Path = TASKS_PATH, *, train_targets: dict[str, int] = TRAIN_TARGETS,
                test_targets: dict[str, int] = TEST_TARGETS,
                legacy_train: bool = True, max_episodes: int = 40_000,
                progress_every: int = 500) -> dict:
    """Materialize a deterministic indexed dataset; require every quota."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    train = _rows("train", train_targets, legacy=legacy_train,
                  max_episodes=max_episodes, progress_every=progress_every)
    test = _rows("test", test_targets, legacy=False,
                 max_episodes=max_episodes, progress_every=progress_every)
    train_seeds = {row["rack_seed"] for row in train}
    test_seeds = {row["rack_seed"] for row in test}
    if train_seeds & test_seeds:
        raise AssertionError("Train/test rack seed leakage")
    train_fingerprints = {state_fingerprint(row) for row in train}
    test_fingerprints = {state_fingerprint(row) for row in test}
    if train_fingerprints & test_fingerprints:
        raise AssertionError("Train/test state leakage")
    temp_path = path.with_name(path.name + ".tmp")
    index_path = path.with_name("tasks.index.json")
    index_temp = index_path.with_name(index_path.name + ".tmp")
    offsets = {"train": [], "test": []}
    try:
        with temp_path.open("wb") as handle:
            for split, rows in (("train", train), ("test", test)):
                for row in rows:
                    offsets[split].append(handle.tell())
                    handle.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        index_temp.write_text(json.dumps(offsets, separators=(",", ":")) + "\n")
        os.replace(temp_path, path)
        os.replace(index_temp, index_path)
    finally:
        temp_path.unlink(missing_ok=True)
        index_temp.unlink(missing_ok=True)
    summary = {
        "train": len(train), "test": len(test),
        "train_scenarios": dict(Counter(row["scenario"] for row in train)),
        "test_scenarios": dict(Counter(row["scenario"] for row in test)),
        "train_rack_seeds": len(train_seeds), "test_rack_seeds": len(test_seeds),
        "tasks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tasks_bytes": path.stat().st_size,
        "seconds": round(time.monotonic() - started, 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@lru_cache(maxsize=4)
def _offsets(path: Path) -> dict[str, list[int]]:
    return json.loads(path.with_name("tasks.index.json").read_text())


def load_task(index: int, split: str, path: str | Path = TASKS_PATH) -> dict:
    path = Path(path)
    offsets = _offsets(path)
    if split not in offsets or index < 0 or index >= len(offsets[split]):
        raise KeyError((split, index))
    with path.open("rb") as handle:
        handle.seek(offsets[split][index])
        row = json.loads(handle.readline())
    if row["split"] != split or row["id"] != index:
        raise ValueError(f"Corrupt task index for {split}:{index}")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generate", nargs="?")
    parser.add_argument("--max-episodes", type=int, default=40_000)
    args = parser.parse_args()
    write_tasks(max_episodes=args.max_episodes)
