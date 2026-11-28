"""Audit v6 quotas, physical reachability, provenance, and held-out leakage."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from physics_v2.engine import legal_targets, validate_task
from physics_v6.tasks import (TASKS_PATH, TEST_SEED_BASE, TEST_TARGETS,
                              TRAIN_SEED_BASE, TRAIN_TARGETS, V4_PATH,
                              game_states, load_task, physical_geometry,
                              state_fingerprint, stratum)


ROOT = Path(__file__).resolve().parents[1]


def _prior_test_positions() -> tuple[set[str], set[tuple]]:
    fingerprints, geometries = set(), set()
    for path in (ROOT / "physics_v3" / "tasks.jsonl",
                 ROOT / "physics_v2" / "tasks.jsonl"):
        with path.open() as handle:
            for line in handle:
                state = json.loads(line)
                if path.parent.name == "physics_v3" and state["split"] != "test":
                    continue
                if path.parent.name == "physics_v2" and state["id"] < 1600:
                    continue
                fingerprints.add(state_fingerprint(state))
                geometries.add(physical_geometry(state))
    for path in (ROOT / "league_v4" / "openings.jsonl",
                 ROOT / "match_cloud_v4" / "snapshots.jsonl"):
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if path.parent.name == "league_v4" and row["split"] != "test":
                    continue
                state = {"phase": "regular", "placement": "none", "group": "open",
                         "balls": row["balls"]}
                fingerprints.add(state_fingerprint(state))
                geometries.add(physical_geometry(state))
    return fingerprints, geometries


def audit(path: str | Path = TASKS_PATH, *, replay_per_split: int = 40) -> dict:
    path = Path(path)
    rows: dict[str, list[dict]] = {"train": [], "test": []}
    with path.open() as handle:
        for line in handle:
            state = json.loads(line)
            split = state.get("split")
            if split not in rows or state.get("id") != len(rows[split]):
                raise AssertionError(f"Bad split or nonconsecutive ID: {split}:{state.get('id')}")
            validate_task(state)
            if state["group"] != state["groups"][state["turn"]]:
                raise AssertionError(f"Wrong active group: {split}:{state['id']}")
            if state["scenario"] != stratum(state):
                raise AssertionError(f"Wrong scenario: {split}:{state['id']}")
            if state["phase"] == "regular" and "8" not in {b["id"] for b in state["balls"]}:
                raise AssertionError(f"Terminal state included: {split}:{state['id']}")
            if state["scenario"].startswith("eight_") and legal_targets(state) != {"8"}:
                raise AssertionError(f"Illegal eight-only label: {split}:{state['id']}")
            rows[split].append(state)

    for split, targets in (("train", TRAIN_TARGETS), ("test", TEST_TARGETS)):
        if Counter(state["scenario"] for state in rows[split]) != targets:
            raise AssertionError(f"{split} scenario quotas differ")
        for index, state in enumerate(rows[split]):
            if load_task(index, split, path) != state:
                raise AssertionError(f"Bad indexed read: {split}:{index}")

    train_seeds = {s["rack_seed"] for s in rows["train"]}
    test_seeds = {s["rack_seed"] for s in rows["test"]}
    if train_seeds & test_seeds:
        raise AssertionError("Train/test rack leakage")
    if not all((s["rack_seed"] < TRAIN_SEED_BASE if s["origin"] == "v4_game_history"
                else TRAIN_SEED_BASE <= s["rack_seed"] < TEST_SEED_BASE)
               for s in rows["train"]):
        raise AssertionError("Train seed outside its namespace")
    if not all(TEST_SEED_BASE <= seed < 780_000_000 for seed in test_seeds):
        raise AssertionError("Test seed outside its namespace")
    train_fingerprints = {state_fingerprint(s) for s in rows["train"]}
    test_fingerprints = {state_fingerprint(s) for s in rows["test"]}
    if len(train_fingerprints) != len(rows["train"]) or len(test_fingerprints) != len(rows["test"]):
        raise AssertionError("Duplicate labeled state")
    if train_fingerprints & test_fingerprints:
        raise AssertionError("Train/test labeled table leakage")
    train_geometry = {physical_geometry(s) for s in rows["train"]}
    test_geometry = {physical_geometry(s) for s in rows["test"]}
    if train_geometry & test_geometry:
        raise AssertionError("Train/test physical table leakage")
    prior_fingerprints, prior_geometry = _prior_test_positions()
    if train_fingerprints & prior_fingerprints or test_fingerprints & prior_fingerprints:
        raise AssertionError("V6 state repeats a previous held-out labeled state")
    if train_geometry & prior_geometry or test_geometry & prior_geometry:
        raise AssertionError("V6 state repeats previous held-out physical geometry")

    legacy = set()
    with V4_PATH.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "train" and row["phase"] == "regular":
                legacy.add(state_fingerprint(row))
    for state in rows["train"]:
        if state["origin"] == "v4_game_history" and state_fingerprint(state) not in legacy:
            raise AssertionError("V4 provenance mismatch")

    # Replay a spread of selected new racks, including endgames, with the same
    # shot generator and Game.play path. Full generation is deterministic too;
    # this catches corrupted or stale rows without simulating every game twice.
    replayed = 0
    for split in ("train", "test"):
        by_seed: dict[int, list[dict]] = defaultdict(list)
        for state in rows[split]:
            if state["origin"] == "varied_rack":
                by_seed[state["rack_seed"]].append(state)
        seeds = sorted(by_seed)
        if replay_per_split and seeds:
            step = max(1, len(seeds) // replay_per_split)
            samples = seeds[::step][:replay_per_split]
            samples += [max(seeds, key=lambda seed: max(s["shot_index"] for s in by_seed[seed]))]
            for seed in set(samples):
                selected = {s["shot_index"]: s for s in by_seed[seed]}
                for regenerated in game_states(seed, max_shots=max(selected)):
                    index = regenerated["shot_index"]
                    if index in selected and state_fingerprint(regenerated) != state_fingerprint(selected[index]):
                        raise AssertionError(f"Simulation replay differs at {split}:{seed}:{index}")
                replayed += 1

    break_train_geometry = {physical_geometry(s) for s in rows["train"]
                            if s["phase"] == "break"}
    break_test_geometry = {physical_geometry(s) for s in rows["test"]
                           if s["phase"] == "break"}
    if len(break_train_geometry) != TRAIN_TARGETS["break"] or \
            len(break_test_geometry) != TEST_TARGETS["break"]:
        raise AssertionError("Break rack geometry did not vary per task")
    summary = {
        "train": len(rows["train"]), "test": len(rows["test"]),
        "train_scenarios": dict(Counter(s["scenario"] for s in rows["train"])),
        "test_scenarios": dict(Counter(s["scenario"] for s in rows["test"])),
        "train_origins": dict(Counter(s["origin"] for s in rows["train"])),
        "test_origins": dict(Counter(s["origin"] for s in rows["test"])),
        "train_rack_seeds": len(train_seeds), "test_rack_seeds": len(test_seeds),
        "train_break_geometries": len(break_train_geometry),
        "test_break_geometries": len(break_test_geometry),
        "replayed_racks": replayed,
        "prior_heldout_positions_checked": len(prior_fingerprints),
        "prior_test_labeled_overlap": 0, "prior_test_physical_overlap": 0,
        "tasks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tasks_bytes": path.stat().st_size,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    audit()
