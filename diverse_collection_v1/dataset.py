"""Freeze a small break/defense/position collector from new, reachable games.

The safety witness is used only to reject impossible or ineffective tables.
It is never placed in a task, prompt, or staged cloud runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from decision_v10.dataset import state_fingerprint
from diverse_collection_v1.reward import IMPORT_THRESHOLD, grade_response
from physics_v2.engine import TABLE, legal_targets, validate_task
from physics_v6.reward import next_pot_opportunity
from play.rack import make_varied_break


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
TASKS_PATH = HERE / "tasks.jsonl"
MANIFEST_PATH = HERE / "manifest.json"
WITNESS_PATH = HERE / "selection_witnesses.json"  # local preflight only
BREAK_BASE = {"train": 3_300_000_000, "test": 3_400_000_000}
SAFETY_BASE = {"train": 3_100_000_000, "test": 3_200_000_000}
POSITION_BASE = {"train": 3_500_000_000, "test": 3_600_000_000}
TARGETS = {"train": {"break": 12, "safety": 12, "position": 12},
           "test": {"break": 4, "safety": 4, "position": 4}}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_hash(state: dict) -> str:
    """Exclude identical physical tables even when ball labels differ."""
    geometry = sorted((round(float(ball["x"]), 5), round(float(ball["y"]), 5))
                      for ball in state["balls"])
    return hashlib.sha256(json.dumps(geometry, separators=(",", ":")).encode()).hexdigest()


def exclusion_index(source_paths: Iterable[str] | None = None) -> tuple[set[str], dict[str, str]]:
    """Index source tables; a manifest can pin the set selected at creation."""
    hashes: set[str] = set()
    files: dict[str, str] = {}
    paths = (sorted(ROOT.rglob("*.jsonl")) if source_paths is None else
             sorted(ROOT / relative for relative in source_paths))
    for path in paths:
        if path == TASKS_PATH or any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        relative = str(path.relative_to(ROOT))
        files[relative] = sha256(path)
        with path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    if (isinstance(row, dict) and isinstance(row.get("balls"), list) and
                            all(isinstance(ball, dict) and
                                {"x", "y"} <= ball.keys() for ball in row["balls"])):
                        hashes.add(geometry_hash(row))
                except (ValueError, TypeError, KeyError):
                    continue
    return hashes, files


def _break_state(seed: int) -> dict:
    state = {"phase": "break", "placement": "behind_line", "group": "open",
             "balls": make_varied_break(seed)["balls"], "rack_seed": seed,
             "shot_index": 0, "turn": 0, "groups": ["open", "open"],
             "origin": "fresh_playable_varied_break", "scenario": "break"}
    validate_task(state)
    return state


def _safety_candidates(seed: int):
    # Generation only. The staged actor runtime needs frozen tasks, not the
    # scripted self-play generator or its private witness search.
    from physics_v6.tasks import game_states

    for state in game_states(seed, max_shots=30):
        if (state["phase"] != "regular" or state["placement"] != "none" or
                state["group"] not in {"solids", "stripes"}):
            continue
        own = next_pot_opportunity(state)
        opponent = next_pot_opportunity({**state, "group": state["groups"][1 - state["turn"]]})
        if own <= .05 and opponent >= .25:
            yield {**state, "scenario": "safety"}, own, opponent


def _witness(state: dict) -> tuple[dict, dict] | None:
    """Find an actual legal defensive outcome without exposing the shot."""
    cue = next(ball for ball in state["balls"] if ball["id"] == "cue")
    targets = [ball for ball in state["balls"] if ball["id"] in legal_targets(state)]
    targets.sort(key=lambda ball: math.dist((ball["x"], ball["y"]),
                                             (cue["x"], cue["y"])))
    for ball in targets[:4]:
        center_angle = math.degrees(math.atan2(ball["y"] - cue["y"],
                                               ball["x"] - cue["x"])) % 360
        for offset in (0, -3, 3):
            for power in (.25, .45):
                shot = {"intent": "safety", "angle_deg": (center_angle + offset) % 360,
                        "power": power, "side_spin": 0, "top_spin": 0,
                        "elevation_deg": 0}
                try:
                    grade = grade_response(json.dumps(shot), state)
                except (AssertionError, ValueError):
                    # A rare Pooltool near-tangent solver failure is a rejected
                    # witness, never a valid training example.
                    continue
                if grade.reward >= IMPORT_THRESHOLD and grade.kind == "effective_legal_defense":
                    return shot, grade.metrics
    return None


def _choose_safeties(split: str, count: int, excluded: set[str],
                     seen: set[str], *, max_episodes: int) -> tuple[list[dict], list[dict]]:
    selected: list[dict] = []
    witnesses: list[dict] = []
    for episode in range(max_episodes):
        if len(selected) >= count:
            break
        seed = SAFETY_BASE[split] + episode
        for candidate, own, opponent in _safety_candidates(seed):
            geometry = geometry_hash(candidate)
            if geometry in excluded or geometry in seen:
                continue
            witness = _witness(candidate)
            if witness is None:
                continue
            shot, metrics = witness
            selected.append(candidate)
            witnesses.append({"split": split, "scenario": "safety",
                              "rack_seed": seed,
                              "shot_index": candidate["shot_index"],
                              "state_sha256": state_fingerprint(candidate),
                              "shot": shot, "own_before": own,
                              "opponent_before": opponent,
                              "metrics": metrics})
            seen.add(geometry)
            break  # One safety table per independently seeded rack.
    if len(selected) < count:
        raise RuntimeError(f"Only {len(selected)}/{count} witness-backed {split} safeties")
    return selected, witnesses


def _position_candidates(seed: int):
    from physics_v6.tasks import game_states

    for state in game_states(seed, max_shots=30):
        if (state["phase"] == "regular" and state["placement"] == "none" and
                state["group"] in {"solids", "stripes"} and
                len(legal_targets(state)) >= 2):
            yield {**state, "scenario": "position"}


def _retained_called_pot(state: dict, shot: dict) -> bool:
    """Cheap preflight before trying four side-spin variants."""
    from decision_v10.harness import _play_parsed, game_from_state
    from physics_v3.schema import parse_shot

    game = game_from_state(state)
    try:
        event = _play_parsed(game, parse_shot(json.dumps(shot), game.task()))
    except (AssertionError, ValueError):
        return False
    return (not event["foul"] and event["called_pot"] and
            game.winner is None and game.turn == state["turn"])


def _spin_witness(state: dict) -> tuple[dict, dict] | None:
    """Find a real called pot with materially better next-shot geometry."""
    from physics_v3.planner import build_hints

    def perturbation_passes(shot: dict) -> int:
        """Reject knife-edge outcomes from tiny aim/spin changes."""
        passes = 0
        for key, delta in (("angle_deg", -.1), ("angle_deg", .1),
                           ("side_spin", -.05), ("side_spin", .05)):
            variant = {**shot, key: shot[key] + delta}
            try:
                result = grade_response(json.dumps(variant), state)
            except (AssertionError, ValueError):
                continue
            passes += result.kind == "effective_spin_position"
        return passes

    hints = [hint for hint in build_hints(state, limit=12)
             if hint["ghost_reachable"] and hint["cue_lane_clear"] and
             hint["object_lane_clear"] and hint["cut_deg"] <= 45]
    for hint in hints[:6]:
        for offset in (0, -.5, .5):
            for power in (.08, .14, .22, .32, .45):
                zero = {"intent": "pot",
                        "angle_deg": (hint["ghost_angle_deg"] + offset) % 360,
                        "power": power, "side_spin": 0, "top_spin": 0,
                        "elevation_deg": 0,
                        "call_ball": hint["ball"], "call_pocket": hint["pocket"]}
                if not _retained_called_pot(state, zero):
                    continue
                for side in (-.8, -.55, .55, .8):
                    shot = {**zero, "side_spin": side}
                    try:
                        grade = grade_response(json.dumps(shot), state)
                    except (AssertionError, ValueError):
                        continue
                    if (grade.reward >= IMPORT_THRESHOLD and
                            grade.kind == "effective_spin_position"):
                        stable = perturbation_passes(shot)
                        if stable >= 3:
                            return shot, {**grade.metrics,
                                          "perturbation_passes": stable}
    return None


def _choose_positions(split: str, count: int, excluded: set[str],
                      seen: set[str], *, max_episodes: int) -> tuple[list[dict], list[dict]]:
    selected: list[dict] = []
    witnesses: list[dict] = []
    for episode in range(max_episodes):
        if len(selected) >= count:
            break
        seed = POSITION_BASE[split] + episode
        for candidate in _position_candidates(seed):
            geometry = geometry_hash(candidate)
            if geometry in excluded or geometry in seen:
                continue
            witness = _spin_witness(candidate)
            if witness is None:
                continue
            shot, metrics = witness
            selected.append(candidate)
            witnesses.append({"split": split, "scenario": "position",
                              "rack_seed": seed,
                              "shot_index": candidate["shot_index"],
                              "state_sha256": state_fingerprint(candidate),
                              "shot": shot, "metrics": metrics})
            seen.add(geometry)
            break
    if len(selected) < count:
        raise RuntimeError(f"Only {len(selected)}/{count} witness-backed {split} positions")
    return selected, witnesses


def build_tasks(*, targets: dict | None = None, max_episodes: int = 50,
                path: Path = TASKS_PATH) -> dict:
    """Materialize balanced tasks and a source-hashed selection manifest."""
    targets = targets or TARGETS
    if set(targets) != {"train", "test"} or any(
        set(targets[split]) != {"break", "safety", "position"} or
        any(type(n) is not int or n < 1 for n in targets[split].values())
        for split in targets
    ):
        raise ValueError("Targets must contain positive break/safety/position train/test quotas")
    if any(len(set(targets[split].values())) != 1 for split in targets):
        raise ValueError("All three scenario quotas must match within each split")
    excluded, sources = exclusion_index()
    seen = set()
    rows = []
    witnesses = []
    for split in ("train", "test"):
        breaks = []
        for episode in range(targets[split]["break"]):
            state = _break_state(BREAK_BASE[split] + episode)
            geometry = geometry_hash(state)
            if geometry in excluded or geometry in seen:
                raise RuntimeError(f"Break geometry overlaps a prior table: {split}:{episode}")
            seen.add(geometry)
            breaks.append(state)
        safeties, evidence = _choose_safeties(
            split, targets[split]["safety"], excluded, seen, max_episodes=max_episodes)
        witnesses.extend(evidence)
        positions, evidence = _choose_positions(
            split, targets[split]["position"], excluded, seen, max_episodes=max_episodes)
        witnesses.extend(evidence)
        # Complete three-scenario cycles preserve balance in short pilots.
        for cycle in zip(breaks, safeties, positions):
            for state in cycle:
                index = sum(row["split"] == split for row in rows)
                row = {**state, "id": index, "split": split}
                row["state_sha256"] = state_fingerprint(row)
                rows.append(row)
    train_seeds = {row["rack_seed"] for row in rows if row["split"] == "train"}
    test_seeds = {row["rack_seed"] for row in rows if row["split"] == "test"}
    if train_seeds & test_seeds:
        raise AssertionError("Train/test seed collision")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.replace(temporary, path)
    manifest = {
        "version": "diverse-collection-v1", "targets": targets,
        "tasks_sha256": sha256(path),
        "source_sha256": sources,
        "excluded_geometry_count": len(excluded),
        "excluded_geometry_set_sha256": hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest(),
        "selected_geometry_sha256": sorted(seen),
        "selected_state_sha256": {split: [row["state_sha256"] for row in rows if row["split"] == split]
                                  for split in ("train", "test")},
        "seed_namespaces": {"break": BREAK_BASE, "safety": SAFETY_BASE,
                            "position": POSITION_BASE},
        "counts": {split: dict(Counter(row["scenario"] for row in rows if row["split"] == split))
                   for split in ("train", "test")},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    # This private preflight log must never be packaged into the actor runtime.
    WITNESS_PATH.write_text(json.dumps(witnesses, indent=2) + "\n")
    return manifest


@lru_cache(maxsize=1)
def _rows() -> dict[str, list[dict]]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest.get("version") != "diverse-collection-v1" or sha256(TASKS_PATH) != manifest["tasks_sha256"]:
        raise ValueError("Collection task data differs from frozen manifest")
    rows = {"train": [], "test": []}
    with TASKS_PATH.open() as handle:
        for line in handle:
            row = json.loads(line)
            split = row["split"]
            if split not in rows or row["id"] != len(rows[split]) or \
                    row["state_sha256"] != state_fingerprint(row):
                raise ValueError("Invalid collection row identity")
            validate_task(row)
            rows[split].append(row)
    if any(dict(Counter(row["scenario"] for row in rows[split])) != manifest["counts"][split]
           for split in rows):
        raise ValueError("Collection scenario count differs from manifest")
    return rows


def count(split: str) -> int:
    return len(_rows()[split])


def load_state(task_id: int, split: str) -> dict:
    if split not in {"train", "test"} or type(task_id) is not int or not 0 <= task_id < count(split):
        raise ValueError("Collection task outside frozen split")
    row = _rows()[split][task_id]
    return {**row, "balls": [ball.copy() for ball in row["balls"]],
            "groups": list(row["groups"])}


def verify_exclusions() -> None:
    """Fail local staging if any prior JSONL source changed since selection."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    for relative, expected in manifest["source_sha256"].items():
        source = ROOT / relative
        if not source.is_file() or sha256(source) != expected:
            raise ValueError(f"Prior geometry source changed: {relative}")
    excluded, sources = exclusion_index(manifest["source_sha256"])
    if sources != manifest["source_sha256"]:
        raise ValueError("Prior geometry source set changed")
    if (len(excluded) != manifest["excluded_geometry_count"] or
            hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest() !=
            manifest["excluded_geometry_set_sha256"] or
            set(manifest["selected_geometry_sha256"]) & excluded):
        raise ValueError("Collection geometry exclusion audit failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generate", nargs="?")
    parser.add_argument("--max-episodes", type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(build_tasks(max_episodes=args.max_episodes)["counts"], indent=2))
