"""Offline reward-order check on saved, strictly replayed v5 *train* shots.

The trained actor is never called. The published v5 reward uses a guarded
search-24 continuation. This audit asks whether its ordering of two different,
clean native shots on one table agrees with the winner produced by a separate
fixed league opponent. No test task or held-out game informs this check.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from decision_v10.harness import _play_parsed, continue_game, game_from_state
from diverse_collection_v5.selection import selected_state
from league_v4.opponents import PhysicsSearchOpponent
from physics_v3.schema import parse_shot


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "diverse_v5_native_sample_report.json"
SOURCE_SHA256 = "12e0bd5b0d36f123b4d9abe3ba5faf2e90dc3635c6608129edf50c2d37c32f42"
SOURCE_EVAL_ID = "evr_f95ef5f75a194702a97160de6a1ce7cc"
FOLLOWUP_CAP = 40
ALTERNATE_SEARCH_BUDGET = 8


def _read_source() -> dict:
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Strict v5 native report changed")
    data = json.loads(raw)
    if data.get("eval_id") != SOURCE_EVAL_ID or len(data.get("rows", [])) != 432:
        raise ValueError("Wrong v5 native evaluation report")
    return data


def _pair_rank(pair: tuple[dict, dict]) -> tuple:
    a, b = pair
    digest = hashlib.sha256(
        f"{a['trajectory_id']}:{b['trajectory_id']}".encode()).hexdigest()
    return (a["winner"] == b["winner"], digest)


def select_pairs(rows: list[dict], max_pairs: int) -> list[tuple[dict, dict]]:
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    by_state: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["schema_valid"] and \
                not row["first_shot_foul"] and row["action"] is not None:
            by_state[(row["source"], row["source_task_id"])].append(row)
    candidates = []
    for key, group in by_state.items():
        pairs = [(a, b) for a, b in itertools.combinations(
            sorted(group, key=lambda item: item["trajectory_id"]), 2)
                 if a["action"] != b["action"]]
        if pairs:
            pairs.sort(key=_pair_rank)
            candidates.append((key, pairs))
    # First cover each physical state, then take extra different-winner pairs.
    first = sorted((pairs[0] for _, pairs in candidates), key=_pair_rank)
    rest = sorted((pair for _, pairs in candidates for pair in pairs[1:]),
                  key=_pair_rank)
    return (first + rest)[:max_pairs]


def _alternate_outcome(state: dict, row: dict) -> dict:
    game = game_from_state(state)
    parsed = parse_shot(json.dumps(row["action"], separators=(",", ":")), game.task())
    event = _play_parsed(game, parsed)
    if event["foul"]:
        raise ValueError("Saved clean native shot became a physical foul")
    if game.winner is None:
        winner, shots = continue_game(
            game, policy=PhysicsSearchOpponent(ALTERNATE_SEARCH_BUDGET),
            max_followup_shots=FOLLOWUP_CAP)
    else:
        winner, shots = game.winner, 0
    return {"winner": winner, "actor_win": None if winner is None else
            winner == state["turn"], "followup_shots": shots,
            "first_called_pot": bool(event["called_pot"])}


def audit(max_pairs: int = 24) -> dict:
    source = _read_source()
    pairs = select_pairs(source["rows"], max_pairs)
    results = []
    for a, b in pairs:
        if (a["split"], a["source"], a["source_task_id"], a["state_sha256"]) != \
                (b["split"], b["source"], b["source_task_id"], b["state_sha256"]):
            raise ValueError("Pair mixes physical tables")
        state = selected_state(a["source"], a["source_task_id"], "train")
        if state["state_sha256"] != a["state_sha256"]:
            raise ValueError("Saved native table changed")
        arms = []
        for row in (a, b):
            arms.append({"trajectory_id": row["trajectory_id"],
                         "v5_reward": row["reward"],
                         "v5_search24_winner": row["winner"],
                         "alternate": _alternate_outcome(state, row)})
        independent = [arm["alternate"]["actor_win"] for arm in arms]
        if None in independent:
            ordering = "alternate_unfinished"
        elif independent[0] == independent[1]:
            ordering = "alternate_same_winner"
        elif arms[0]["v5_reward"] == arms[1]["v5_reward"]:
            ordering = "reward_tied_alt_winner_differs"
        elif (arms[0]["v5_reward"] > arms[1]["v5_reward"]) == independent[0]:
            ordering = "reward_agrees_with_alt_winner"
        else:
            ordering = "reward_reverses_alt_winner"
        results.append({"source": a["source"], "source_task_id": a["source_task_id"],
                        "scenario": a["scenario"], "state_sha256": a["state_sha256"],
                        "ordering": ordering, "arms": arms})
    counts = Counter(row["ordering"] for row in results)
    decisive_rows = [row for row in results if row["ordering"] in {
        "reward_agrees_with_alt_winner", "reward_reverses_alt_winner"}]
    material_rows = [row for row in decisive_rows if abs(
        row["arms"][0]["v5_reward"] - row["arms"][1]["v5_reward"]) >= .02]
    material_reversals = sum(row["ordering"] == "reward_reverses_alt_winner"
                             for row in material_rows)
    material_states = {(row["source"], row["source_task_id"])
                       for row in material_rows}
    material_scenarios = {row["scenario"] for row in material_rows}
    # This old 432-shot sample is exploratory. A hard pre-long-stage reward
    # gate needs many independent tables and scenario types, not many pairs
    # from the same few tables or inversions on near-tied reward values.
    pass_gate = (len(material_rows) >= 20 and len(material_states) >= 12 and
                 len(material_scenarios) >= 8 and material_reversals <=
                 len(material_rows) // 10 and
                 not counts["reward_tied_alt_winner_differs"])
    return {"version": "v18-train-only-native-reward-order-v1",
            "source_report_sha256": SOURCE_SHA256,
            "source_eval_id": SOURCE_EVAL_ID,
            "policy": "league_v4.PhysicsSearchOpponent(max_simulations=8)",
            "policy_relationship": "Separate implementation with a related direct-pot planner",
            "followup_cap": FOLLOWUP_CAP,
            "requested_pairs": max_pairs,
            "evaluated_pairs": len(results),
            "distinct_train_states": len({(r["source"], r["source_task_id"])
                                          for r in results}),
            "counts": dict(counts),
            "decisive_different_winner_pairs": len(decisive_rows),
            "material_different_winner_pairs": len(material_rows),
            "material_distinct_train_states": len(material_states),
            "material_scenarios": sorted(material_scenarios),
            "material_reward_reversals": material_reversals,
            "reward_alignment_gate_pass": pass_gate,
            "limitations": [
                "Native actions are a small on-policy train subset, not a held-out skill evaluation.",
                "The alternate opponent shares direct-pot geometry with search24 and is not a human opponent.",
                "An unfinished 40-shot alternate continuation supplies no winner label.",
                "A passed alignment check does not authorize long training without the other v18 gates.",
            ],
            "rows": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pairs", type=int, default=24)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diverse_collection_v18_reward_audit_report.json")
    args = parser.parse_args()
    result = audit(args.max_pairs)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
