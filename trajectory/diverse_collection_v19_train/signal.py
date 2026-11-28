"""Regrade the sealed v18 native actions under v19's dual reward offline.

This never changes the v18 screen or its failed three-repeat gate. It uses the
physically audited first shots plus an independently replayed alternate outcome
for every clean continuation. The v19 task weights are selected only after this
new reward's same-prompt variation has been measured.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from diverse_collection_v18_signal.manifest import rows_for
from diverse_collection_v19_train.reward import (
    ALTERNATE_WEIGHT, PRIMARY_WEIGHT, TACTICAL_WEIGHT,
)
from diverse_collection_v19_train.selection import (
    ORIGINAL_WEIGHTED_GATE, QUALIFIED_REPEATS,
)


ROOT = Path(__file__).resolve().parents[1]
ALT_OUTCOMES = ROOT / "v19_alt8_outcomes.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def regraded_signal(profile: str, eval_id: str, v18_summary: dict) -> dict:
    """Return the exact v19 reward signal and revised six-repeat eligibility."""
    gates = v18_summary.get("gates", {})
    _check(v18_summary.get("signal_gates_pass") is False and
           type(gates) is dict and len(gates) == 9 and
           {name for name, passed in gates.items() if passed is False} ==
           {ORIGINAL_WEIGHTED_GATE} and
           all(type(passed) is bool for passed in gates.values()),
           "Original v18 screen must visibly fail only its weighted gate")
    native = ROOT / f".trajectory-v18-full1608-{profile}-native.jsonl"
    offline = ROOT / f".trajectory-v18-signal-full1608-{profile}-offline-state.json"
    _check(all(path.is_file() for path in (native, offline, ALT_OUTCOMES)),
           "Strict v18 native and full v19 alternate regrade artifacts are required")
    original = json.loads(offline.read_text())
    alternate = json.loads(ALT_OUTCOMES.read_text())
    _check(original.get("profile") == profile and
           original.get("mode") == "full1608" and
           type(original.get("rows")) is dict and len(original["rows"]) == 1608 and
           alternate.get("profile") == profile and
           alternate.get("source_eval_id") == eval_id and
           alternate.get("native_export_sha256") == _sha(native) and
           alternate.get("offline_state_sha256") == _sha(offline),
           "V19 alternate outcomes differ from the pinned full v18 native screen")
    outcomes = alternate.get("outcomes_by_trajectory_id")
    _check(type(outcomes) is dict and set(outcomes) == set(original["rows"]),
           "V19 alternate regrade lacks an exact outcome for every native shot")
    expected = {(row["split"], row["source"], row["source_task_id"]): row
                for row in rows_for("full1608")}
    groups = defaultdict(list)
    kind_counts = Counter()
    for line in native.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        tid = record["trajectory_id"]
        row = original["rows"].get(tid)
        _check(row is not None and record["status"] == "completed" and
               record["termination_reason"] == "ENV_DONE",
               "V19 source contains an unknown or unfinished native shot")
        grade = json.loads(record["reward_explanation"])
        key = (row["split"], row["source"], row["source_task_id"])
        _check(key in expected and row["state_sha256"] == expected[key]["state_sha256"]
               and grade["reward"] == row["reward"] and
               grade["schema_valid"] == row["schema_valid"] and
               grade["kind"] in {"continued_game", "first_shot_win",
                                 "first_shot_loss", "first_shot_foul", "invalid_action"},
               "V19 source grade or public table differs from native explanation")
        kind_counts[grade["kind"]] += 1
        alt = outcomes[tid]
        if grade["kind"] == "continued_game":
            _check(type(alt) is dict and
                   type(alt.get("alternate_winner")) is int and
                   alt["alternate_winner"] in (0, 1) and
                   alt.get("alternate_outcome") in (0, 1, 0.0, 1.0) and
                   type(alt.get("alternate_followup_shots")) is int and
                   1 <= alt["alternate_followup_shots"] <= 40 and
                   alt["alternate_outcome"] ==
                       float(alt["alternate_winner"] == expected[key]["turn"]),
                   "V19 alternate continuation is missing or internally inconsistent")
            new_reward = round(PRIMARY_WEIGHT * grade["continuation_outcome"] +
                               ALTERNATE_WEIGHT * alt["alternate_outcome"] +
                               TACTICAL_WEIGHT * grade["tactical_reward"], 6)
        else:
            _check(alt is None, "Terminal or invalid first shot must skip alternate")
            new_reward = grade["reward"]
        groups[key].append({"trajectory_id": tid, "action": row["action"],
                            "schema_valid": row["schema_valid"],
                            "first_shot_foul": row["first_shot_foul"],
                            "reward": new_reward})
    _check(set(groups) == set(expected) and sum(map(len, groups.values())) == 1608,
           "V19 offline regrade did not cover all 201 fixed prompts")
    per_state = []
    for key, samples in sorted(groups.items()):
        _check(len(samples) == 8, "V19 regrade lost an exact-prompt replicate")
        clean = [row for row in samples if row["schema_valid"] and
                 not row["first_shot_foul"]]
        distinct = len({json.dumps(row["action"], sort_keys=True) for row in clean})
        spread = max((row["reward"] for row in clean), default=0) - \
                 min((row["reward"] for row in clean), default=0)
        eligible = len(clean) >= 2 and distinct >= 2 and spread >= .02
        ref = expected[key]
        per_state.append({"split": key[0], "source": key[1],
                          "source_task_id": key[2], "scenario": ref["scenario"],
                          "bucket": ref["bucket"],
                          "state_sha256": ref["state_sha256"],
                          "eligible_joint_signal": eligible,
                          "clean_reward_spread": round(spread, 6),
                          "distinct_clean_actions": distinct})
    train = [row for row in per_state if row["split"] == "train"]
    dev = [row for row in per_state if row["split"] == "test"]
    hard_rare = sum(row["eligible_joint_signal"] for row in train
                    if row["bucket"] in {"hard", "hard-provisional", "rare"})
    anchors = sum(row["eligible_joint_signal"] for row in train
                  if row["bucket"] == "anchor")
    weighted_numerator = QUALIFIED_REPEATS * hard_rare + anchors
    weighted_denominator = 474 + (QUALIFIED_REPEATS - 1) * hard_rare
    fraction = weighted_numerator / weighted_denominator
    new_gates = {
        "train_joint_signal_at_least_30pct":
            sum(row["eligible_joint_signal"] for row in train) >= math.ceil(.30 * 129),
        "weighted_474_state_curriculum_signal_at_least_30pct": fraction >= .30,
        "development_joint_signal_at_least_eight_groups":
            sum(row["eligible_joint_signal"] for row in dev) >= 8,
        "development_joint_signal_four_nonbreak_strata":
            len({row["scenario"] for row in dev if row["scenario"] != "break" and
                 row["eligible_joint_signal"]}) >= 4,
    }
    return {"version": "v19-dual-outcome-offline-signal-v1",
            "source_eval_id": eval_id, "profile": profile,
            "native_export_sha256": _sha(native),
            "offline_state_sha256": _sha(offline),
            "alternate_outcomes_sha256": _sha(ALT_OUTCOMES),
            "original_v18_signal_gates_pass": False,
            "original_v18_failed_gate": ORIGINAL_WEIGHTED_GATE,
            "original_v18_weighted_eligibility":
                v18_summary["weighted_curriculum_eligibility_estimate"],
            "native_actions_regraded": 1608,
            "kind_counts": dict(kind_counts),
            "eligible_train_groups": sum(row["eligible_joint_signal"] for row in train),
            "eligible_development_groups": sum(row["eligible_joint_signal"] for row in dev),
            "qualifying_hard_or_rare_states": hard_rare,
            "qualified_anchors": anchors,
            "qualified_repeats": QUALIFIED_REPEATS,
            "weighted_eligible_numerator": weighted_numerator,
            "weighted_train_tasks": weighted_denominator,
            "weighted_eligible_fraction": round(fraction, 6),
            "gates": new_gates, "all_gates_pass": all(new_gates.values()),
            "per_state": per_state}
