"""Independent reward-order audit on the decisive v18 *train* native shots.

The training reward continues games with GuardedSearchOpponent(24). Here a
separate league implementation, PhysicsSearchOpponent(8), judges whether
materially preferred clean first shots also tend to win. This is a fallible
surrogate audit, but it blocks a long run when the reward systematically
prefers shots that lose under another fixed continuation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from decision_v10.harness import _play_parsed, continue_game, game_from_state
from diverse_collection_v18_signal.report import replay_native_record
from diverse_collection_v18_train.selection import _sha
from diverse_collection_v5.selection import selected_state
from league_v4.opponents import PhysicsSearchOpponent
from physics_v3.schema import parse_shot


MAX_PAIRS = 96
FOLLOWUP_CAP = 40
ALT_SEARCH_BUDGET = 8
MAX_AUDIT_WORKERS = 4


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _native_rows(profile: str, path: Path, eval_id: str) -> tuple[list[dict], dict]:
    _check(profile in {"pilot-v14-4096", "step49-league-v4-4096"} and
           path.is_file() and eval_id.startswith("evr_"),
           "Unknown v18 native profile, export, or evaluation")
    paid = path.parent / f".trajectory-v18-full1608-{profile}-paid-state.json"
    offline = path.parent / f".trajectory-v18-signal-full1608-{profile}-offline-state.json"
    _check(paid.is_file() and offline.is_file(),
           "Strict paid and offline native receipts are required")
    paid_saved = json.loads(paid.read_text())
    offline_saved = json.loads(offline.read_text())
    _check(paid_saved.get("eval_id") == eval_id and
           paid_saved.get("profile") == profile and
           paid_saved.get("mode") == "full1608" and
           offline_saved.get("profile") == profile and
           offline_saved.get("mode") == "full1608",
           "Native export differs from paid fixed-prompt evaluation")
    strict = offline_saved.get("rows", {})
    _check(isinstance(strict, dict) and len(strict) == 1608,
           "Strict physical replay lacks all 1608 v18 shots")
    records = []
    tids = set()
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            tid = record["trajectory_id"]
        except Exception as exc:
            raise ValueError(f"Malformed native line {line_number}") from exc
        _check(tid not in tids and tid in strict and
               record["task"]["profile"] == profile and
               record["task"]["mode"] == "full1608" and
               record["status"] == "completed" and
               record["termination_reason"] == "ENV_DONE",
               f"Native line {line_number} differs from strict replay")
        tids.add(tid)
        records.append(record)
    _check(len(records) == len(tids) == 1608 and set(strict) == tids,
           "Native export is incomplete or differs from strict replay")
    return records, strict


def _pair_rank(pair: tuple[dict, dict]) -> tuple:
    a, b = pair
    digest = hashlib.sha256(
        f"{a['trajectory_id']}:{b['trajectory_id']}".encode()).hexdigest()
    return (-abs(a["reward"] - b["reward"]),
            -(a["winner"] != b["winner"]), digest)


def select_pairs(rows: list[dict], max_pairs: int = MAX_PAIRS) -> list[tuple[dict, dict]]:
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("Pair limit must be positive")
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["schema_valid"] and \
                not row["first_shot_foul"] and row["action"] is not None:
            grouped[(row["scenario"], row["source"], row["source_task_id"])].append(row)
    per_scenario: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    extras = []
    for (scenario, _source, _task_id), group in grouped.items():
        pairs = [(a, b) for a, b in itertools.combinations(
            sorted(group, key=lambda row: row["trajectory_id"]), 2)
                 if a["action"] != b["action"] and
                 abs(a["reward"] - b["reward"]) >= .02]
        if pairs:
            pairs.sort(key=_pair_rank)
            per_scenario[scenario].append(pairs[0])
            extras.extend(pairs[1:])
    for scenario in per_scenario:
        per_scenario[scenario].sort(key=_pair_rank)
    first: list[tuple[dict, dict]] = []
    scenarios = sorted(per_scenario)
    while any(per_scenario.values()) and len(first) < max_pairs:
        for scenario in scenarios:
            if per_scenario[scenario] and len(first) < max_pairs:
                first.append(per_scenario[scenario].pop(0))
    if len(first) < max_pairs:
        first.extend(sorted(extras, key=_pair_rank)[:max_pairs - len(first)])
    return first


def _alternate_outcome(state: dict, row: dict) -> dict:
    game = game_from_state(state)
    parsed = parse_shot(json.dumps(row["action"], separators=(",", ":")), game.task())
    event = _play_parsed(game, parsed)
    _check(not event["foul"], "Strictly clean first shot became a foul")
    if game.winner is None:
        winner, followup = continue_game(
            game, policy=PhysicsSearchOpponent(ALT_SEARCH_BUDGET),
            max_followup_shots=FOLLOWUP_CAP)
    else:
        winner, followup = game.winner, 0
    return {"winner": winner,
            "actor_win": None if winner is None else winner == state["turn"],
            "followup_shots": followup,
            "first_called_pot": bool(event["called_pot"])}


def _alternate_task(item: tuple[dict, dict]) -> dict:
    return _alternate_outcome(*item)


def _checked_replay(row: dict, record_by_tid: dict, replay_cache: dict) -> None:
    """Replay each native trajectory once, checking every selected occurrence."""
    tid = row["trajectory_id"]
    if tid not in replay_cache:
        replay_cache[tid] = replay_native_record(record_by_tid[tid])
    _check(replay_cache[tid] == row,
           "Selected native reward pair differs from exact physical replay")


def audit_v18_native(profile: str, native_path: Path, eval_id: str,
                     max_pairs: int = MAX_PAIRS) -> dict:
    """Return the frozen diversity and reversal gate from paid native shots."""
    records, strict = _native_rows(profile, Path(native_path), eval_id)
    record_by_tid = {row["trajectory_id"]: row for row in records}
    pairs = select_pairs(list(strict.values()), max_pairs)
    _check(len(pairs) >= 20,
           "V18 native train screen contains too few material clean action pairs")
    tasks = {}
    replay_cache = {}
    for a, b in pairs:
        key_a = (a["split"], a["source"], a["source_task_id"], a["state_sha256"],
                 a["prompt_sha256"])
        key_b = (b["split"], b["source"], b["source_task_id"], b["state_sha256"],
                 b["prompt_sha256"])
        _check(key_a == key_b and a["split"] == "train" and
               a["action"] != b["action"],
               "Reward pair mixes prompts or repeats one action")
        state = selected_state(a["source"], a["source_task_id"], "train")
        _check(state["state_sha256"] == a["state_sha256"],
               "Native reward pair differs from frozen physical table")
        for row in (a, b):
            tid = row["trajectory_id"]
            _checked_replay(row, record_by_tid, replay_cache)
            tasks.setdefault(tid, (state, row))
    # The alternate continuation is CPU-heavy. Spawn workers only after all
    # selected native shots have passed the exact prompt/reward audit.
    task_ids = sorted(tasks)
    with ProcessPoolExecutor(max_workers=min(MAX_AUDIT_WORKERS, os.cpu_count() or 1),
                             mp_context=get_context("spawn")) as pool:
        outcomes = dict(zip(task_ids, pool.map(
            _alternate_task, (tasks[tid] for tid in task_ids), chunksize=1)))
    results = []
    for a, b in pairs:
        arms = []
        for row in (a, b):
            tid = row["trajectory_id"]
            arms.append({"trajectory_id": tid, "v18_reward": row["reward"],
                         "v18_search24_winner": row["winner"],
                         "alternate": outcomes[tid]})
        independent = [arm["alternate"]["actor_win"] for arm in arms]
        if None in independent:
            ordering = "alternate_unfinished"
        elif independent[0] == independent[1]:
            ordering = "alternate_same_winner"
        elif arms[0]["v18_reward"] == arms[1]["v18_reward"]:
            ordering = "reward_tied_alt_winner_differs"
        elif (arms[0]["v18_reward"] > arms[1]["v18_reward"]) == independent[0]:
            ordering = "reward_agrees_with_alt_winner"
        else:
            ordering = "reward_reverses_alt_winner"
        results.append({"source": a["source"], "source_task_id": a["source_task_id"],
                        "scenario": a["scenario"],
                        "state_sha256": a["state_sha256"],
                        "prompt_sha256": a["prompt_sha256"],
                        "reward_spread": abs(a["reward"] - b["reward"]),
                        "ordering": ordering, "arms": arms})
    counts = Counter(row["ordering"] for row in results)
    local_divergence_tids = sorted({row["trajectory_id"] for pair in pairs
                                    for row in pair
                                    if row["local_continuation_divergence"]})
    decisive = [row for row in results if row["ordering"] in
                {"reward_agrees_with_alt_winner", "reward_reverses_alt_winner"}]
    states = {(row["source"], row["source_task_id"]) for row in decisive}
    scenarios = {row["scenario"] for row in decisive}
    reversals = counts["reward_reverses_alt_winner"]
    gate = (len(decisive) >= 20 and len(states) >= 12 and
            len(scenarios) >= 8 and reversals <= len(decisive) // 10 and
            counts["reward_tied_alt_winner_differs"] == 0)
    return {"version": "v18-native-train-reward-alignment-v1",
            "profile": profile, "source_eval_id": eval_id,
            "native_export_sha256": _sha(Path(native_path).read_bytes()),
            "reward_and_winner_source": "native_explanation_after_formula_and_first_event_audit",
            "selected_pair_local_continuation_mismatch_trajectory_ids":
                local_divergence_tids,
            "policy": "league_v4.PhysicsSearchOpponent(max_simulations=8)",
            "policy_relationship": "Separate implementation with related direct-pot geometry",
            "followup_cap": FOLLOWUP_CAP,
            "requested_pairs": max_pairs, "evaluated_pairs": len(results),
            "material_clean_pairs": len(pairs),
            "counts": dict(counts),
            "decisive_different_winner_pairs": len(decisive),
            "material_distinct_train_states": len(states),
            "material_scenarios": sorted(scenarios),
            "material_reward_reversals": reversals,
            "reward_alignment_gate_pass": gate,
            "limitations": [
                "Alternate search shares direct-pot geometry with the training continuation.",
                "An unfinished 40-shot alternate continuation has no winner label.",
                "Native search24 winners are canonical; local search24 continuation can diverge after the verified first event.",
                "This train-state reward audit is not a held-out game skill result.",
            ],
            "rows": results}
