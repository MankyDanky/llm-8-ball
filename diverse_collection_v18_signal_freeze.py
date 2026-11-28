"""Seal the v18 signal manifest from audited mining and v17 confirmation.

`preview` is read-only. `seal` changes only local files after the completed
mining report and exact-live 200-game report pass their pinned provenance and
split checks. Neither command creates a Trajectory resource.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from decision_v10.harness import game_from_state
from diverse_collection_v5.selection import SELECTION_PATH, selected_state
from diverse_collection_v18_mining.protocol import PROFILES as MINING_PROFILES
from diverse_collection_v18_mining.selection import (MANIFEST_PATH as MINING_MANIFEST_PATH,
                                                     manifest as mining_manifest)
from diverse_collection_v18_mining_run import nominate
from diverse_collection_v18_signal.manifest import (
    EXPECTED_MANIFEST_SHA256, MANIFEST_PATH, SEALED_VERSION, VERSION,
    V6_SCENARIOS, _geometry_sha, _source_rows, generate_manifest,
    validate_manifest)
from diverse_collection_v18_signal.protocol import (
    PILOT_CANDIDATE_PROFILE, PLAYABLE_FIXED_PROFILE, public_state_sha256)
from hybrid_live_protocol_gate_v17.report import promotion_summary


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "diverse_collection_v18_signal"
PROVISIONAL_SNAPSHOT = PACKAGE / "manifest.provisional.v3.json"
MANIFEST_SOURCE = PACKAGE / "manifest.py"
V17_STATE = ROOT / ".trajectory-hybrid-live-protocol-gate-v17-state.json"
MINING_STATE_TEMPLATE = ".trajectory-v18-mining-{profile}-state.json"
PROVISIONAL_SHA256 = "440d73acb31c0f9a59a054790af0590047a5b2f60d5e01eb106c1fc02182b47f"
PILOT_CHECKPOINT_ID = MINING_PROFILES["pilot-v14-4096"]["checkpoint_id"]


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _row(source: str, source_id: int, split: str, bucket: str) -> dict:
    state = selected_state(source, source_id, split)
    game = game_from_state(state)
    public_sha = public_state_sha256(game)
    if public_sha != state["state_sha256"]:
        raise ValueError("Frozen source public state hash changed")
    return {"split": split, "source": source, "source_task_id": source_id,
            "scenario": state["scenario"], "state_sha256": public_sha,
            "geometry_sha256": _geometry_sha(state),
            "rack_seed": state["rack_seed"], "shot_index": state["shot_index"],
            "phase": state["phase"], "placement": state["placement"],
            "group": state["group"], "turn": state["turn"], "bucket": bucket}


def _provisional() -> dict:
    source = PROVISIONAL_SNAPSHOT if PROVISIONAL_SNAPSHOT.is_file() else MANIFEST_PATH
    raw = source.read_bytes()
    if _sha(raw) != PROVISIONAL_SHA256:
        raise ValueError("Pinned provisional v18 manifest snapshot changed or is missing")
    value = json.loads(raw)
    if value.get("version") != VERSION or value != generate_manifest():
        raise ValueError("Provisional v18 source no longer regenerates")
    validate_manifest(value)
    return value


def validate_mining_report(path: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    report = json.loads(raw)
    profile = report.get("profile")
    if profile not in MINING_PROFILES:
        raise ValueError("Mining report has unknown parent profile")
    state_path = ROOT / MINING_STATE_TEMPLATE.format(profile=profile)
    state = _json(state_path)
    candidate = mining_manifest()
    if (state.get("report_sha256") != _sha(raw) or
            report.get("version") != "diverse-v18-native-mining-report-v1" or
            report.get("eval_id") != state.get("eval_id") or
            report.get("bench_id") != state.get("bench_id") or
            report.get("runtime_sha256") != state.get("runtime_sha256") or
            report.get("manifest_sha256") != _sha(MINING_MANIFEST_PATH.read_bytes()) or
            state.get("manifest_sha256") != report.get("manifest_sha256") or
            report.get("checkpoint_id") != MINING_PROFILES[profile]["checkpoint_id"] or
            state.get("checkpoint_id") != report.get("checkpoint_id") or
            report.get("summary", {}).get("candidate_ids_by_scenario") !=
            candidate["candidate_ids_by_scenario"] or
            report.get("summary") != nominate(report.get("rows", []), profile)):
        raise ValueError("Mining report differs from pinned native replay or nomination rule")
    return report, _sha(raw)


def experimental_parent_gate(promotion: dict, native_env_done: int,
                             failed_rollouts: int) -> dict:
    """Predeclare a narrow training-only exception; fouls remain visible."""
    interval = promotion.get("rack_bootstrap_95_interval")
    seat_scores = promotion.get("seat_scores")
    cohort_scores = promotion.get("cohort_scores")
    candidate_foul = promotion["candidate_foul_rate"]
    fixed_foul = promotion["fixed_foul_rate"]
    checks = {
        "native_200_of_200": native_env_done == 200 and failed_rollouts == 0 and
                             promotion.get("games") == 200,
        "candidate_wins_at_least_70_percent":
            promotion.get("candidate_wins", -1) >= 140,
        "bootstrap_lower_above_parity":
            isinstance(interval, list) and len(interval) == 2 and interval[0] > .5,
        "both_seats_at_least_parity":
            isinstance(seat_scores, dict) and set(seat_scores) == {"0", "1"} and
            all(score >= .5 for score in seat_scores.values()),
        "both_cohorts_at_least_parity":
            isinstance(cohort_scores, dict) and
            set(cohort_scores) == {"break", "post"} and
            all(score >= .5 for score in cohort_scores.values()),
        "invalid_shots_no_higher":
            promotion.get("invalid_actor_shots", 1) <=
            promotion.get("invalid_fixed_shots", 0),
        "draws_at_most_four": promotion.get("draws", 5) <= 4 and
                              promotion.get("shot_limit_draws", 5) <= 4,
        "nonpromotion_is_foul_regression":
            promotion.get("predeclared_checkpoint_promotion_gate", {}).get("passed")
            is False and candidate_foul > fixed_foul,
    }
    return {
        "criterion": ("200/200 native games; candidate wins >= 70%; paired-rack "
                      "bootstrap lower 95% > 0.5; both seats and opening cohorts "
                      ">= 0.5; invalid shots <= fixed; draws <= 4. "
                      "Training-only exception records the foul-rate gap and "
                      "does not promote the playable bot."),
        "checks": checks, "passed": all(checks.values()),
        "candidate_wins": promotion["candidate_wins"],
        "candidate_win_fraction": round(promotion["candidate_wins"] / 200, 6),
        "candidate_foul_rate": candidate_foul,
        "fixed_foul_rate": fixed_foul,
        "foul_rate_gap": round(candidate_foul - fixed_foul, 6),
    }


def validate_v17_decision(path: Path) -> tuple[dict, dict, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    report = json.loads(raw)
    state = _json(V17_STATE)
    saved = state.get("reports", {}).get("confirm", {})
    promotion = report.get("promotion", {})
    if (saved.get("sha256") != _sha(raw) or
            saved.get("eval_id") != report.get("run_id") or
            state.get("evals", {}).get("confirm", {}).get("eval_id") != report.get("run_id") or
            state.get("specs", {}).get("confirm", {}).get("bench_id") != report.get("bench_id") or
            report.get("candidate_checkpoint_id") != PILOT_CHECKPOINT_ID or
            report.get("native_env_done") != 200 or
            report.get("failed_rollouts") != 0 or
            promotion.get("stage") != "confirm" or promotion.get("games") != 200 or
            promotion.get("predeclared_checkpoint_promotion_gate", {}).get("passed") not in
            (True, False) or
            promotion != promotion_summary(report.get("rows", []), stage="confirm")):
        raise ValueError("V17 confirmation is not the pinned strict 200-game decision")
    promoted = promotion["predeclared_checkpoint_promotion_gate"]["passed"]
    gate = experimental_parent_gate(promotion, report["native_env_done"],
                                    report["failed_rollouts"])
    experimental = not promoted and gate["passed"]
    decision = {
        "selected_live_profile": (PILOT_CANDIDATE_PROFILE if promoted
                                  else PLAYABLE_FIXED_PROFILE),
        "selected_training_profile": (PILOT_CANDIDATE_PROFILE if
                                      promoted or experimental else PLAYABLE_FIXED_PROFILE),
        "v17_promotion_passed": promoted,
        "experimental_parent": experimental,
        "experimental_parent_gate": gate,
        "v17_candidate_foul_rate": gate["candidate_foul_rate"],
        "v17_fixed_foul_rate": gate["fixed_foul_rate"],
        "v17_foul_rate_gap": gate["foul_rate_gap"],
    }
    return decision, report, _sha(raw)


def build_sealed_manifest(provisional: dict, nominations: dict,
                          profile: str, *, v17_decision: dict,
                          mining_report_sha256: str,
                          mining_eval_id: str, v17_confirm_report_sha256: str,
                          v17_confirm_eval_id: str) -> dict:
    """Replace only the 75 hard placeholders; keep all development and rare rows."""
    if provisional.get("version") != VERSION or profile not in MINING_PROFILES or \
            profile != v17_decision.get("selected_training_profile"):
        raise ValueError("Cannot seal a non-provisional source or unknown profile")
    candidate_map = mining_manifest()["candidate_ids_by_scenario"]
    chosen_map = nominations.get("selected_ids_by_scenario")
    if (nominations.get("candidate_ids_by_scenario") != candidate_map or
            not isinstance(chosen_map, dict) or set(chosen_map) != set(V6_SCENARIOS) or
            any(not isinstance(ids, list) or len(ids) != 5 or
                len(set(ids)) != 5 or
                not set(ids) <= set(candidate_map[scenario])
                for scenario, ids in chosen_map.items())):
        raise ValueError("On-policy nominations are not five of eight per stratum")
    original = provisional["modes"]["full1608"]
    fixed_dev = [row for row in original if row["split"] == "test" and
                 row["source"] == "v6"]
    fixed_rare = [row for row in original if row["source"] == "v1"]
    if len(fixed_dev) != 60 or len(fixed_rare) != 36:
        raise ValueError("Provisional development or rare states changed")
    used_racks = {row["rack_seed"] for row in fixed_dev + fixed_rare}
    used_states = {row["state_sha256"] for row in fixed_dev + fixed_rare}
    used_geometry = {row["geometry_sha256"] for row in fixed_dev + fixed_rare}

    def add_unique(row: dict) -> None:
        if (row["rack_seed"] in used_racks or
                row["state_sha256"] in used_states or
                row["geometry_sha256"] in used_geometry):
            raise ValueError("Nominated table overlaps protected development/rare or train")
        used_racks.add(row["rack_seed"])
        used_states.add(row["state_sha256"])
        used_geometry.add(row["geometry_sha256"])

    hard: dict[str, list[dict]] = {}
    for scenario in V6_SCENARIOS:
        hard[scenario] = [_row("v6", source_id, "train", "hard-provisional")
                          for source_id in chosen_map[scenario]]
        if any(row["scenario"] != scenario for row in hard[scenario]):
            raise ValueError("Nominated source table has wrong stratum")
        for row in hard[scenario]:
            add_unique(row)

    anchors: dict[str, list[dict]] = {}
    replaced = 0
    for scenario in V6_SCENARIOS:
        old = [row for row in original if row["split"] == "train" and
               row["source"] == "v6" and row["scenario"] == scenario and
               row["bucket"] == "anchor"]
        if len(old) != 2:
            raise ValueError("Provisional anchor shape changed")
        anchors[scenario] = []
        source_ids = {row["source_task_id"] for row in old}
        candidate_ids = set(candidate_map[scenario])
        replacement_refs = (ref for ref in _source_rows("train", scenario)
                            if ref["source_task_id"] not in candidate_ids | source_ids)
        for row in old:
            if row["rack_seed"] in used_racks or \
                    row["state_sha256"] in used_states or \
                    row["geometry_sha256"] in used_geometry:
                continue
            add_unique(row)
            anchors[scenario].append(row)
            if len(anchors[scenario]) == 2:
                break
        if len(anchors[scenario]) < 2:
            for ref in replacement_refs:
                row = _row("v6", ref["source_task_id"], "train", "anchor")
                if row["rack_seed"] in used_racks or \
                        row["state_sha256"] in used_states or \
                        row["geometry_sha256"] in used_geometry:
                    continue
                add_unique(row)
                anchors[scenario].append(row)
                if len(anchors[scenario]) == 2:
                    break
        if len(anchors[scenario]) != 2:
            raise ValueError(f"Cannot preserve two unique anchors in {scenario}")
        replaced += sum(row not in old for row in anchors[scenario])

    rare_train = [row for row in fixed_rare if row["split"] == "train"]
    rare_test = [row for row in fixed_rare if row["split"] == "test"]
    full = ([row for scenario in V6_SCENARIOS
             for row in hard[scenario] + anchors[scenario]] +
            fixed_dev + rare_train + rare_test)
    dev_by_scenario = {scenario: [row for row in fixed_dev
                                  if row["scenario"] == scenario]
                       for scenario in V6_SCENARIOS}
    fallback = ([row for scenario in V6_SCENARIOS for row in hard[scenario][:2]] +
                [dev_by_scenario[scenario][0] for scenario in V6_SCENARIOS] +
                rare_train + rare_test[:11])
    sealed = {
        "version": SEALED_VERSION,
        "v5_selection_sha256": _sha(SELECTION_PATH.read_bytes()),
        "provisional_manifest_sha256": PROVISIONAL_SHA256,
        "mining_manifest_sha256": _sha(MINING_MANIFEST_PATH.read_bytes()),
        "mining_report_sha256": mining_report_sha256,
        "v17_confirm_report_sha256": v17_confirm_report_sha256,
        "mining_eval_id": mining_eval_id,
        "v17_confirm_eval_id": v17_confirm_eval_id,
        "selection_rule": ("five train-only on-policy nominees per stratum; "
                           "preserve provisional anchors when nonoverlapping, "
                           "then deterministic source-rank replacement"),
        "anchor_replacements": replaced,
        "nominations_pending_mining": False,
        "v17_live_protocol_pending": False,
        "selected_live_profile": v17_decision["selected_live_profile"],
        "selected_training_profile": profile,
        "v17_promotion_passed": v17_decision["v17_promotion_passed"],
        "experimental_parent": v17_decision["experimental_parent"],
        "experimental_parent_gate": v17_decision["experimental_parent_gate"],
        "v17_candidate_foul_rate": v17_decision["v17_candidate_foul_rate"],
        "v17_fixed_foul_rate": v17_decision["v17_fixed_foul_rate"],
        "v17_foul_rate_gap": v17_decision["v17_foul_rate_gap"],
        "samples_per_fixed_prompt": 8,
        "modes": {"full1608": full, "fallback640": fallback},
    }
    if [row for row in full if row["split"] == "test" and row["source"] == "v6"] != fixed_dev or \
            [row for row in full if row["source"] == "v1"] != fixed_rare:
        raise ValueError("Seal changed protected development or rare tables")
    validate_manifest(sealed)
    return sealed


def prepare(mining_path: Path, v17_path: Path, requested_profile: str) -> tuple[dict, dict]:
    provisional = _provisional()
    mining, mining_sha = validate_mining_report(mining_path)
    decision, v17, v17_sha = validate_v17_decision(v17_path)
    profile = decision["selected_training_profile"]
    if profile != requested_profile or mining["profile"] != profile:
        raise ValueError("Mining profile and requested profile must match v17 training decision")
    sealed = build_sealed_manifest(
        provisional, mining["summary"], profile, v17_decision=decision,
        mining_report_sha256=mining_sha, mining_eval_id=mining["eval_id"],
        v17_confirm_report_sha256=v17_sha,
        v17_confirm_eval_id=v17["run_id"])
    raw = (json.dumps(sealed, sort_keys=True, indent=2) + "\n").encode()
    info = {**decision,
            "mining_eval_id": mining["eval_id"],
            "v17_confirm_eval_id": v17["run_id"],
            "provisional_manifest_sha256": PROVISIONAL_SHA256,
            "sealed_manifest_sha256": _sha(raw),
            "mining_report_sha256": mining_sha,
            "v17_confirm_report_sha256": v17_sha,
            "full_prompt_groups": len(sealed["modes"]["full1608"]),
            "fallback_prompt_groups": len(sealed["modes"]["fallback640"]),
            "anchor_replacements": sealed["anchor_replacements"],
            "development_v6_preserved": 60,
            "rare_v1_preserved": 36,
            "no_cloud_resource_created": True}
    return sealed, info


def seal(sealed: dict, info: dict) -> dict:
    current = json.loads(MANIFEST_PATH.read_text())
    if current.get("version") == SEALED_VERSION:
        if current != sealed or EXPECTED_MANIFEST_SHA256 != info["sealed_manifest_sha256"]:
            raise ValueError("Existing sealed manifest differs; never overwrite it")
        return {**info, "already_sealed": True}
    if _sha(MANIFEST_PATH.read_bytes()) != PROVISIONAL_SHA256:
        raise ValueError("Provisional manifest changed before seal")
    if any((ROOT / f".trajectory-v18-full1608-{profile}-paid-state.json").exists()
           for profile in MINING_PROFILES):
        raise ValueError("Paid v18 signal receipt exists; inspect before changing spec")
    if not PROVISIONAL_SNAPSHOT.is_file():
        PROVISIONAL_SNAPSHOT.write_bytes(MANIFEST_PATH.read_bytes())
    if _sha(PROVISIONAL_SNAPSHOT.read_bytes()) != PROVISIONAL_SHA256:
        raise ValueError("Provisional snapshot changed")
    source = MANIFEST_SOURCE.read_text()
    pattern = r'EXPECTED_MANIFEST_SHA256 = "[0-9a-f]{64}"'
    replacement = f'EXPECTED_MANIFEST_SHA256 = "{info["sealed_manifest_sha256"]}"'
    updated, count = re.subn(pattern, replacement, source)
    if count != 1:
        raise ValueError("Cannot pin sealed SHA in manifest source")
    raw = (json.dumps(sealed, sort_keys=True, indent=2) + "\n").encode()
    if _sha(raw) != info["sealed_manifest_sha256"]:
        raise ValueError("Sealed manifest bytes changed before write")
    temp_manifest = MANIFEST_PATH.with_name(MANIFEST_PATH.name + f".{os.getpid()}.tmp")
    temp_source = MANIFEST_SOURCE.with_name(MANIFEST_SOURCE.name + f".{os.getpid()}.tmp")
    temp_manifest.write_bytes(raw)
    temp_source.write_text(updated)
    # If interrupted between replaces, the pinned provisional snapshot lets
    # the operator rerun this exact command to finish the same seal.
    os.replace(temp_source, MANIFEST_SOURCE)
    os.replace(temp_manifest, MANIFEST_PATH)
    return {**info, "already_sealed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "seal"))
    parser.add_argument("--mining-report", type=Path, required=True)
    parser.add_argument("--v17-confirm-report", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(MINING_PROFILES), required=True)
    args = parser.parse_args()
    sealed, info = prepare(args.mining_report, args.v17_confirm_report, args.profile)
    if args.command == "seal":
        info = seal(sealed, info)
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
