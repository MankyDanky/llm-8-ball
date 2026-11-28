"""Offline native-row replay and strictly within-identical-prompt signal audit."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from decision_v10.harness import _play_parsed, game_from_state
from diverse_collection_v3.reward import OUTCOME_WEIGHT, TACTICAL_WEIGHT
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.reward import _tactical_reward
from diverse_collection_v18_signal.harness import REWARD_NAME, pinned_state
from diverse_collection_v18_signal.manifest import (EXPECTED_MANIFEST_SHA256,
                                                    SAMPLES_PER_PROMPT, rows_for)
from diverse_collection_v18_signal.protocol import messages, prompt_sha256
from diverse_collection_v18_signal.spec import task_name
from physics_v3.schema import parse_shot
from physics_v6.reward import next_pot_opportunity
from physics_v8.guard import PhysicsStateError


MAX_LOCAL_CONTINUATION_MISMATCH_FRACTION = .02
GRADE_FIELDS = {"reward", "kind", "schema_valid", "tactical_reward",
                "tactical_kind", "continuation_outcome", "winner",
                "followup_shots", "first_event", "tactical_metrics",
                "invalid_action"}
FIRST_SHOT_FIELDS = {"kind", "schema_valid", "tactical_reward",
                     "tactical_kind", "first_event", "tactical_metrics"}


def _json_normalize(value):
    """Native JSON turns engine pocket-event tuples into lists."""
    return json.loads(json.dumps(value, sort_keys=True))


def _native_grade(saved: dict, actor: int, component_value: object) -> dict:
    native = {key: saved[key] for key in GRADE_FIELDS}
    _check(type(native["schema_valid"]) is bool and
           type(native["followup_shots"]) is int and
           0 <= native["followup_shots"] <= 40 and
           type(native["tactical_metrics"]) is dict and
           type(native["reward"]) in (int, float) and
           type(native["tactical_reward"]) in (int, float) and
           math.isfinite(native["reward"]) and
           math.isfinite(native["tactical_reward"]) and
           0 <= native["reward"] <= 1 and
           0 <= native["tactical_reward"] <= 1 and
           math.isclose(float(component_value), native["reward"], abs_tol=1e-6),
           "Native reward fields are malformed or disagree with component")
    kind = native["kind"]
    first = native["first_event"]
    if kind == "continued_game":
        _check(native["schema_valid"] and type(first) is dict and
               first.get("foul") is False and first.get("winner_after") is None and
               native["winner"] in (0, 1) and
               native["continuation_outcome"] == float(native["winner"] == actor) and
               native["followup_shots"] >= 1,
               "Native continuation outcome is inconsistent with first shot")
        expected_reward = round(OUTCOME_WEIGHT * native["continuation_outcome"] +
                                TACTICAL_WEIGHT * native["tactical_reward"], 6)
    elif kind == "first_shot_win":
        _check(native["schema_valid"] and type(first) is dict and
               first.get("foul") is False and first.get("winner_after") == actor and
               native["winner"] == actor and native["continuation_outcome"] == 1.0 and
               native["followup_shots"] == 0,
               "Native first-shot win is inconsistent")
        expected_reward = 1.0
    elif kind in {"first_shot_loss", "first_shot_foul"}:
        _check(native["schema_valid"] and type(first) is dict and
               native["followup_shots"] == 0 and
               (first.get("foul") is True if kind == "first_shot_foul" else
                first.get("foul") is False) and
               (native["winner"], native["continuation_outcome"]) in
               {(1 - actor, 0.0), (None, None)},
               "Native first-shot loss/foul is inconsistent")
        expected_reward = 0.0
    elif kind == "invalid_action":
        _check(native["schema_valid"] is False and first is None and
               native["winner"] == 1 - actor and
               native["continuation_outcome"] == 0.0 and
               native["followup_shots"] == 0 and
               native["tactical_reward"] == 0.0,
               "Native invalid-action grade is inconsistent")
        expected_reward = 0.0
    else:
        raise ValueError(f"Unknown native reward kind: {kind}")
    _check(native["reward"] == expected_reward,
           "Native reward arithmetic differs from frozen terminal/tactical formula")
    return native


def _local_first_only(raw: str, state: dict) -> dict:
    """Audit the physical first event even if local continuation cannot finish."""
    game = game_from_state(state)
    actor = state["turn"]
    before = (next_pot_opportunity(game.task(1 - actor))
              if state["phase"] == "regular" else None)
    parsed = parse_shot(raw, game.task())
    first = _play_parsed(game, parsed)
    _check(first["winner_after"] is None and not first["foul"],
           "Local first shot unexpectedly became terminal or foul")
    tactical, kind, metrics = _tactical_reward(state, game, parsed, first, before)
    return {"kind": "continued_game", "schema_valid": True,
            "tactical_reward": tactical, "tactical_kind": kind,
            "first_event": first, "tactical_metrics": metrics}


def audit_native_reward(raw: str, state: dict, saved: dict,
                        component_value: object) -> dict:
    """Use native winner/reward after exact first-shot and formula verification."""
    native = _native_grade(saved, state["turn"], component_value)
    local_error = None
    try:
        local = grade_response(raw, state).summary()
    except (RuntimeError, PhysicsStateError) as exc:
        _check(native["kind"] == "continued_game",
               "Local first-shot grade failed before continuation")
        local = _local_first_only(raw, state)
        local_error = f"{type(exc).__name__}: {exc}"
    _check(all(_json_normalize(local[key]) == native[key]
               for key in FIRST_SHOT_FIELDS),
           "Native and local first-event/tactical replays differ")
    if native["kind"] != "continued_game":
        _check(local_error is None and
               all(_json_normalize(local[key]) == native[key]
                   for key in GRADE_FIELDS if key != "invalid_action"),
               "Native first-shot terminal reward differs from physical replay")
    divergence = (native["kind"] == "continued_game" and
                  (local_error is not None or
                   any(local[key] != native[key] for key in
                       ("winner", "continuation_outcome", "reward"))))
    followup_changed = (native["kind"] == "continued_game" and
                        local_error is None and
                        local["followup_shots"] != native["followup_shots"])
    return {"native": native, "local": local, "local_error": local_error,
            "local_continuation_divergence": divergence,
            "local_followup_shots_changed": followup_changed}


def _check(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def replay_native_record(record: dict) -> dict:
    """Require a completed native step and independently rerun Game.play + grade."""
    task = record["task"]
    mode, profile, split, source, source_id = (
        task[key] for key in ("mode", "profile", "split", "source", "source_task_id"))
    state = pinned_state(mode, split, source, source_id)
    manifest_row = next(row for row in rows_for(mode)
                        if (row["split"], row["source"], row["source_task_id"]) ==
                        (split, source, source_id))
    _check(record["task_name"] == task_name(mode, profile, manifest_row),
           "Native task label differs from fixed spec")
    expected_messages = messages(state, profile)
    actual_messages = record["messages"]
    _check(record["status"] == "completed" and
           record["termination_reason"] == "ENV_DONE" and
           len(actual_messages) == 3 and
           actual_messages[:2] == expected_messages and
           actual_messages[2]["role"] == "assistant" and
           isinstance(actual_messages[2].get("content"), str),
           "Incomplete native row or prompt differs from exact live protocol")
    explanation_identity = {
        "mode": mode, "profile": profile, "split": split,
        "source": source, "source_task_id": source_id,
        "scenario": state["scenario"], "state_sha256": state["state_sha256"],
        "prompt_sha256": prompt_sha256(state, profile),
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
    }
    _check(record["reward_name"] == REWARD_NAME,
           "Native reward component name changed")
    saved = json.loads(record["reward_explanation"])
    _check(type(saved) is dict and
           set(saved) == set(explanation_identity) | GRADE_FIELDS and
           all(saved[key] == value for key, value in explanation_identity.items()),
           "Native reward explanation identity differs from fixed prompt")
    raw = actual_messages[2]["content"]
    audited = audit_native_reward(raw, state, saved, record["reward_value"])
    native, local = audited["native"], audited["local"]
    action = (parse_shot(actual_messages[2]["content"], state).payload
              if native["schema_valid"] else None)
    row = next(row for row in rows_for(mode)
               if (row["split"], row["source"], row["source_task_id"]) ==
               (split, source, source_id))
    return {
        "trajectory_id": record["trajectory_id"],
        "task_name": record["task_name"], "mode": mode, "profile": profile,
        "split": split, "source": source, "source_task_id": source_id,
        "scenario": row["scenario"], "bucket": row["bucket"],
        "state_sha256": state["state_sha256"],
        "prompt_sha256": explanation_identity["prompt_sha256"],
        "schema_valid": native["schema_valid"],
        "first_shot_foul": bool(native["first_event"] and native["first_event"]["foul"]),
        "reward": native["reward"], "winner": native["winner"], "action": action,
        "tactical_kind": native["tactical_kind"],
        "tactical_metrics": native["tactical_metrics"],
        "native_reward_arithmetic_valid": True,
        "local_continuation_divergence": audited["local_continuation_divergence"],
        "local_continuation_winner": local.get("winner"),
        "local_continuation_reward": local.get("reward"),
        "local_continuation_error": audited["local_error"],
        "local_followup_shots_changed": audited["local_followup_shots_changed"],
    }


def signal_summary(rows: list[dict], mode: str, profile: str) -> dict:
    """Never compare across tasks, states, prompt hashes, or presentation seeds."""
    expected = {(row["split"], row["source"], row["source_task_id"]): row
                for row in rows_for(mode)}
    groups: dict[tuple, list[dict]] = defaultdict(list)
    tids: set[str] = set()
    for row in rows:
        _check(row["mode"] == mode and row["profile"] == profile and
               isinstance(row["trajectory_id"], str) and
               row["trajectory_id"] not in tids, "Mixed profile or duplicate trajectory")
        _check(row.get("native_reward_arithmetic_valid") is True and
               type(row.get("local_continuation_divergence")) is bool and
               type(row.get("local_followup_shots_changed")) is bool,
               "Native reward arithmetic or local continuation audit is missing")
        tids.add(row["trajectory_id"])
        key = (row["split"], row["source"], row["source_task_id"])
        _check(key in expected and row["state_sha256"] == expected[key]["state_sha256"]
               and row["bucket"] == expected[key]["bucket"],
               "Trajectory does not match frozen state/bucket")
        groups[key].append(row)
    _check(set(groups) == set(expected) and
           len(rows) == len(expected) * SAMPLES_PER_PROMPT,
           "Native screen is incomplete")
    per_state = []
    for key, group in sorted(groups.items()):
        _check(len(group) == SAMPLES_PER_PROMPT and
               len({row["prompt_sha256"] for row in group}) == 1 and
               len({row["task_name"] for row in group}) == 1,
               "Eight native samples must share exactly one task and prompt")
        clean = [row for row in group if row["schema_valid"] and
                 not row["first_shot_foul"]]
        distinct_clean = len({json.dumps(row["action"], sort_keys=True)
                              for row in clean})
        spread = (max(row["reward"] for row in clean) -
                  min(row["reward"] for row in clean)) if len(clean) >= 2 else 0.0
        actor = expected[key]["turn"]
        winners = {row["winner"] for row in clean}
        eligible = distinct_clean >= 2 and spread >= .02
        per_state.append({
            "split": key[0], "source": key[1], "source_task_id": key[2],
            "scenario": expected[key]["scenario"], "bucket": expected[key]["bucket"],
            "state_sha256": expected[key]["state_sha256"],
            "prompt_sha256": group[0]["prompt_sha256"],
            "schema_valid": sum(row["schema_valid"] for row in group),
            "clean": len(clean), "distinct_clean_actions": distinct_clean,
            "clean_reward_spread": round(spread, 6),
            "eligible_joint_signal": eligible,
            "local_continuation_mismatches": sum(
                row["local_continuation_divergence"] for row in group),
            "clean_winner_variation": {actor, 1 - actor} <= winners,
            "useful_defense": any(
                row["tactical_kind"] == "clean_defensive_leave" and
                row["tactical_metrics"].get("positive_drop", 0) >= .05
                for row in clean),
            "useful_side_spin": any(
                row["tactical_metrics"].get("positive_spin_gain", 0) >= .01
                and bool(row["action"] and row["action"].get("side_spin"))
                for row in clean),
        })
    train = [row for row in per_state if row["split"] == "train"]
    dev = [row for row in per_state if row["split"] == "test"]
    hard_rare = sum(row["eligible_joint_signal"] for row in train
                    if row["bucket"] in {"hard-provisional", "rare"})
    anchors = sum(row["eligible_joint_signal"] for row in train
                  if row["bucket"] == "anchor")
    weighted_fraction = ((3 * hard_rare + anchors) / (474 + 2 * hard_rare))
    winner_strata = {row["scenario"] for row in train
                     if row["scenario"] != "break" and
                     row["eligible_joint_signal"] and row["clean_winner_variation"]}
    development_strata = {row["scenario"] for row in dev
                          if row["scenario"] != "break" and
                          row["eligible_joint_signal"]}
    mismatched = sorted(row["trajectory_id"] for row in rows
                        if row["local_continuation_divergence"])
    followup_changed = sorted(row["trajectory_id"] for row in rows
                              if row["local_followup_shots_changed"])
    allowed_mismatches = math.floor(MAX_LOCAL_CONTINUATION_MISMATCH_FRACTION *
                                    len(rows))
    gates = {
        "local_continuation_winner_reward_mismatch_at_most_2pct":
            len(mismatched) <= allowed_mismatches,
        "schema_valid_at_least_95pct":
            sum(row["schema_valid"] for row in per_state) >= math.ceil(.95 * len(rows)),
        "screened_train_joint_signal_at_least_30pct":
            sum(row["eligible_joint_signal"] for row in train) >= math.ceil(.30 * len(train)),
        "weighted_474_state_curriculum_signal_at_least_30pct": weighted_fraction >= .30,
        "winner_variation_eight_nonbreak_strata": len(winner_strata) >= 8,
        "development_joint_signal_at_least_eight_groups":
            sum(row["eligible_joint_signal"] for row in dev) >= 8,
        "development_joint_signal_four_nonbreak_strata":
            len(development_strata) >= 4,
        "defense_in_train_and_development":
            any(row["useful_defense"] for row in train) and
            any(row["useful_defense"] for row in dev),
        "spin_in_train_and_development":
            any(row["useful_side_spin"] for row in train) and
            any(row["useful_side_spin"] for row in dev),
    }
    by_bucket = {bucket: {"groups": count,
                          "eligible_joint_signal": sum(
                              row["eligible_joint_signal"] for row in per_state
                              if row["bucket"] == bucket)}
                 for bucket, count in Counter(row["bucket"] for row in per_state).items()}
    return {
        "native_rollouts": len(rows), "prompt_groups": len(per_state),
        "groups_by_bucket": by_bucket,
        "eligible_train_groups": sum(row["eligible_joint_signal"] for row in train),
        "eligible_development_groups": sum(row["eligible_joint_signal"] for row in dev),
        "native_reward_arithmetic_verified": len(rows),
        "normalized_first_event_tactical_verified": len(rows),
        "local_continuation_winner_reward_mismatches": len(mismatched),
        "local_continuation_mismatch_fraction":
            round(len(mismatched) / len(rows), 6),
        "local_continuation_mismatch_limit": allowed_mismatches,
        "local_continuation_mismatch_trajectory_ids": mismatched,
        "local_followup_shot_count_changed_trajectory_ids": followup_changed,
        "weighted_curriculum_eligibility_estimate": round(weighted_fraction, 6),
        "winner_variation_nonbreak_strata": sorted(winner_strata),
        "development_signal_nonbreak_strata": sorted(development_strata),
        "gates": gates,
        "signal_gates_pass": all(gates.values()),
        "long_training_authorized": False,
        "qualification_note": ("Provisional hard nomination and v17 live protocol are "
                               "unsealed; fallback640 is exploratory only. "
                               "Independent reward alignment and game gates remain."),
        "per_state": per_state,
    }
