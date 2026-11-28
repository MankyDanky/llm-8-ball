"""Explicitly experimental v19 dual-reward GSPO20, retaining failed holdout evidence.

`plan` is offline. `freeze` records the completed native signal, failed
third-policy audit, and 200-game parent decision before writing a curriculum.
`upload`/`submit` require --paid, posted bills, and the same immutable
evidence. By default they also require a guarded wallet quote; an explicit
user-authorized --wallet-waiver records the balance and headroom as unknown.
Cloud runs are detached, but Trajectory has no provider-side dollar or
total-rollout stop. No cloud write occurs on import.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (MODEL, ORG, checked_client, posted_costs,
                              source_checkpoint)
from diverse_collection_v3_pilot import PROJECT_ID, amount, require
from diverse_collection_v18_signal.manifest import (MANIFEST_PATH as SIGNAL_MANIFEST,
                                                     manifest as signal_manifest,
                                                     rows_for as signal_rows_for)
from diverse_collection_v18_signal.spec import require_submission_ready
from diverse_collection_v19_train.packaging import runtime_digest, stage_runtime
from diverse_collection_v19_train.selection import (MANIFEST_PATH, generate_manifest,
                                                    manifest, qualified_from_regrade,
                                                    pinned_state)
from diverse_collection_v19_train.signal import ALT_OUTCOMES, regraded_signal
from diverse_collection_v19_train.exploratory_spec import build_spec as long_experimental_spec
from diverse_collection_v19_train.spec import build_spec as base_spec, task_spec
from diverse_collection_v19_train.harness import REWARD_NAME
from diverse_collection_v19_train.reward import grade_response as grade_v19_response
from diverse_collection_v18_signal.protocol import messages, prompt_sha256
from hybrid_live_protocol_gate_v17.harness import (CANDIDATE_CHECKPOINT_ID,
                                                   STEP49_CHECKPOINT_ID)
from hybrid_live_protocol_gate_v17.report import promotion_summary
from hybrid_live_protocol_gate_v17_run import (REPORT as V17_REPORT,
                                                read_state as read_v17_state)
import hybrid_continuation_gate_v16_run as budget_v16
from trajectory_wallet_snapshot_v18 import checked_wallet as guarded_wallet


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-v19-exploratory-pilot20-state.json"
GATE_RECEIPT = ROOT / ".trajectory-v19-exploratory-gate-receipt.json"
SIGNAL_REPORT = ROOT / ".trajectory-v19-exploratory-signal-replayed.json"
REGRADING_REPORT = ROOT / ".trajectory-v19-exploratory-dual-regrade.json"
ALIGNMENT_REPORT = ROOT / ".trajectory-v19-exploratory-v18-alignment-failure.json"
THIRD_POLICY_REPORT = ROOT / ".trajectory-v19-exploratory-third-policy-audit.json"
FAILED_V18_ALIGNMENT = ROOT / "v19_alignment_preflight.json"
THIRD_POLICY_SOURCE = ROOT / "v19_third_policy_audit_report.json"
PILOT_STEPS = 20
BATCH_SIZE = 8
GROUP_SIZE = 8
NOMINAL_TRAIN_ROLLOUTS = PILOT_STEPS * BATCH_SIZE * GROUP_SIZE
ATTEMPT_ALLOWANCE = 10 * NOMINAL_TRAIN_ROLLOUTS
VAL_TASKS = 72
VAL_ROUNDS_ALLOWANCE = 5
VAL_ATTEMPT_ALLOWANCE = 2 * VAL_ROUNDS_ALLOWANCE * VAL_TASKS
DIAGNOSTIC_SCENARIOS = (("v6", "break"), ("v6", "broad_open"),
                        ("v6", "broad_stripes"), ("v6", "bih_solids"),
                        ("v6", "eight_solids"), ("v1", "safety"))
DIAGNOSTIC_ATTEMPT_ALLOWANCE = len(DIAGNOSTIC_SCENARIOS)
PRICE_PAD = Decimal("3")
OPTIMIZER_ALLOWANCE = Decimal("10")
STAGE_CAP = Decimal("50")
TRAINING_ENVELOPE = Decimal("100")
COLLECTION_HOLDS = Decimal("9")
PROTECTED_FLOOR = budget_v16.RECONCILED_WALLET_FLOOR + COLLECTION_HOLDS
OLD_PILOT_ID = "trn_b07b1d247325418f84588877df4d80e2"
OLD_CONTINUATION_ID = "trn_9ed4c854167c4ebfa5bcb15b7c52bcfd"
MAX_OBSERVED_DIAGNOSTIC_UNIT = Decimal("0.0009473119166666666")
EXPERIMENTAL_MIN_SCORE = .70


def build_spec(profile: str):
    """Keep the diagnostic image fixed while meeting Trajectory's 1024-char description limit."""
    full = long_experimental_spec(profile)
    description = base_spec(profile).description + (
        " EXPERIMENTAL: independent third-policy reversal gate failed "
        "(3/12, 25% versus 20% limit). That policy lost 6/24 fresh paired "
        "games to search8. No skill claim or browser promotion follows "
        "without a held-out full-game comparison.")
    require(len(description) <= 1024, "Experimental cloud spec description is too long")
    return full.model_copy(update={"description": description})


def experimental_parent_gate(promotion: dict) -> dict:
    """Separate train-only rule; never changes the v17 deployment promotion."""
    interval = promotion["rack_bootstrap_95_interval"]
    foul_gap = round(promotion["candidate_foul_rate"] -
                     promotion["fixed_foul_rate"], 6)
    checks = {
        "candidate_score_at_least_70pct":
            promotion["candidate_score"] >= EXPERIMENTAL_MIN_SCORE,
        "paired_lower_95_above_parity": interval[0] > .5,
        "both_seats_at_least_parity":
            set(promotion["seat_scores"]) == {"0", "1"} and
            all(promotion["seat_scores"][seat] >= .5 for seat in ("0", "1")),
        "both_opening_cohorts_at_least_parity":
            set(promotion["cohort_scores"]) == {"break", "post"} and
            all(promotion["cohort_scores"][cohort] >= .5
                for cohort in ("break", "post")),
        "no_invalid_action_regression":
            promotion["invalid_actor_shots"] <= promotion["invalid_fixed_shots"],
        "at_most_four_draws":
            promotion["draws"] <= 4 and promotion["shot_limit_draws"] <= 4,
        "nonpromotion_is_foul_regression":
            promotion["predeclared_checkpoint_promotion_gate"]["passed"] is False
            and foul_gap > 0,
    }
    return {"criterion": "train-only experimental checkpoint; not browser promotion",
            "checks": checks, "passed": all(checks.values()),
            "candidate_score": promotion["candidate_score"],
            "paired_lower_95_score": interval[0],
            "candidate_foul_rate": promotion["candidate_foul_rate"],
            "fixed_foul_rate": promotion["fixed_foul_rate"],
            "candidate_foul_rate_gap": foul_gap}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def options() -> dict:
    """Match exact live 4096-token shot control, with finite GSPO updates."""
    return {
        "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
        "max_output_tokens_per_turn": 4096,
        "max_output_tokens_per_trajectory": 8192,
        "max_turns_per_trajectory": 2,
        "trajectory_timeout_seconds": 3600,
        "algorithm": "gspo", "num_steps": PILOT_STEPS,
        "batch_size": BATCH_SIZE, "group_size": GROUP_SIZE,
        "max_concurrent_trajectories": 96,
        "train_on_zero_advantage": False,
        "learning_rate": 1e-5, "lr_warmup_steps": 2,
        "lr_hold_steps": PILOT_STEPS, "lr_min_ratio": .1,
        "val_interval_steps": 5, "val_num_tasks": VAL_TASKS,
        "val_trajectories_per_task": 1,
        "val_max_concurrent_trajectories": 32,
        "val_reasoning_effort": "off", "val_temperature": 0.0,
        "val_top_p": 1.0, "val_max_output_tokens_per_turn": 4096,
        "val_max_output_tokens_per_trajectory": 8192,
        "val_max_turns_per_trajectory": 2,
        "val_trajectory_timeout_seconds": 3600,
        "load_weights_only": True,
    }


def options_sha256() -> str:
    return _sha(_canonical(options()))


def plan() -> dict:
    preview = generate_manifest()
    train = [r for r in preview["rows"] if r["split"] == "train"]
    dev = [r for r in preview["rows"] if r["split"] == "test"]
    return {"organization": ORG, "model": MODEL,
            "stage": "pilot20", "options": options(),
            "options_sha256": options_sha256(),
            "unique_train_states": len(train),
            "train_strata": dict(Counter(r["scenario"] for r in train)),
            "unique_development_states": len(dev),
            "development_strata": dict(Counter(r["scenario"] for r in dev)),
            "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "allowed_attempts_for_budget_projection": ATTEMPT_ALLOWANCE,
            "validation_attempt_allowance": VAL_ATTEMPT_ALLOWANCE,
            "stage_cap_credits": str(STAGE_CAP),
            "protected_floor_credits": str(PROTECTED_FLOOR),
            "signal_manifest_sha256": preview["signal_manifest_sha256"],
            "curriculum_frozen": MANIFEST_PATH.is_file(),
            "requires_full1608_v18_screen_and_dual_reward_regrade": True,
            "requires_recorded_disjoint_third_policy_failure": True,
            "original_v18_signal_and_alignment_gates_failed": True,
            "experimental_training_only": True,
            "promotion_eligible_without_full_game_evaluation": False,
            "requires_v17_200_game_parent_decision": True,
            "requires_training_image_native_diagnostic": True,
            "default_requires_guarded_wallet": True,
            "user_authorized_wallet_waiver_available": True,
            "requires_reconciled_posted_bills": True,
            "sealed_300_state_eval": preview["sealed_300_state_eval"],
            "provider_dollar_or_rollout_autostop": False,
            "no_cloud_resource_created": True}


def v17_parent(client) -> dict:
    """Use only a completed, pinned exact-browser-protocol confirmation."""
    saved = read_v17_state()
    record = saved.get("reports", {}).get("confirm", {})
    path = V17_REPORT["confirm"]
    require(path.is_file() and record.get("sha256") == _sha(path.read_bytes()),
            "V17 exact-live 200-game confirmation report is missing or changed")
    report = json.loads(path.read_text())
    run_id = report.get("run_id")
    promotion = report.get("promotion", {})
    gate = promotion.get("predeclared_checkpoint_promotion_gate", {})
    require(run_id and record.get("eval_id") == run_id and
            record.get("checkpoint_id") == CANDIDATE_CHECKPOINT_ID and
            report.get("candidate_checkpoint_id") == CANDIDATE_CHECKPOINT_ID and
            report.get("native_env_done") == 200 and
            report.get("failed_rollouts") == 0 and
            len(report.get("rows", [])) == 200 and
            promotion.get("stage") == "confirm" and
            type(gate.get("passed")) is bool,
            "V17 confirmation is not a complete pinned parent decision")
    require(promotion_summary(report["rows"], stage="confirm") == promotion,
            "V17 native rows do not reproduce the pinned promotion decision")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    require(run.status == "completed" and run.agent_id == PROJECT_ID and
            run.parent_checkpoint_id == CANDIDATE_CHECKPOINT_ID and
            progress.total_rollouts == progress.terminal_rollouts == 200 and
            progress.remaining_rollouts == 0 and progress.live is not None and
            progress.live.scored_rollouts == 200 and
            progress.live.failed_rollouts == 0,
            "V17 provider run differs from pinned native confirmation")
    experimental = experimental_parent_gate(promotion)
    use_candidate = gate["passed"] or experimental["passed"]
    if use_candidate:
        from hybrid_checkpoint_gate_v14_run import checked_candidate
        checked_candidate(client, {}, CANDIDATE_CHECKPOINT_ID)
        profile = "pilot-v14-4096"
        checkpoint = CANDIDATE_CHECKPOINT_ID
    else:
        profile = "step49-league-v4-4096"
        checkpoint = STEP49_CHECKPOINT_ID
    if not gate["passed"]:
        # Browser deployment remains on the fixed reference when the
        # predeclared promotion gate fails, even if research training uses
        # the winning candidate as an experimental continuation parent.
        source_checkpoint(client, PROJECT_ID)
    playable_profile = ("pilot-v14-4096" if gate["passed"] else
                        "step49-league-v4-4096")
    return {"profile": profile, "parent_checkpoint_id": checkpoint,
            "v17_eval_id": run_id, "v17_report_sha256": record["sha256"],
            "selected_training_profile": profile,
            "selected_live_profile": playable_profile,
            "v17_candidate_promoted": gate["passed"],
            "v17_promotion_passed": gate["passed"],
            "v17_experimental_training_parent":
                experimental["passed"] and not gate["passed"],
            "experimental_parent_gate": experimental,
            "v17_candidate_score": promotion["candidate_score"],
            "v17_paired_lower_95_score":
                promotion["rack_bootstrap_95_interval"][0],
            "v17_candidate_foul_rate": promotion["candidate_foul_rate"],
            "v17_fixed_foul_rate": promotion["fixed_foul_rate"],
            "v17_foul_rate_gap": experimental["candidate_foul_rate_gap"]}


def _alignment_audits(profile: str, signal: dict, regrade: dict) -> tuple[dict, dict]:
    """Pin both failures without turning the exploratory pilot into a pass."""
    require(FAILED_V18_ALIGNMENT.is_file() and THIRD_POLICY_SOURCE.is_file(),
            "V18 alignment failure and v19 independent holdout audit are required")
    failed = json.loads(FAILED_V18_ALIGNMENT.read_text())
    third = json.loads(THIRD_POLICY_SOURCE.read_text())
    native_sha = regrade["native_export_sha256"]
    offline_sha = regrade["offline_state_sha256"]
    require(failed.get("source_eval_id") == signal["eval_id"] and
            failed.get("profile") == profile and
            failed.get("native_export_sha256") == native_sha and
            failed.get("reward_alignment_gate_pass") is False and
            failed.get("decisive_different_winner_pairs", 0) >= 20 and
            failed.get("material_reward_reversals", 0) >
                failed.get("decisive_different_winner_pairs", 0) // 10,
            "Original v18 reward-alignment failure changed or was hidden")
    require(third.get("source_eval_id") == signal["eval_id"] and
            third.get("profile") == profile and
            third.get("source_native_export_sha256") == native_sha and
            third.get("source_offline_state_sha256") == offline_sha and
            third.get("source_native_rollouts") == 1608 and
            third.get("third_policy_gate_pass") is False and
            type(third.get("gates")) is dict and
            {name for name, passed in third["gates"].items()
             if passed is False} == {"third_policy_reversals_at_most_20pct"} and
            all(type(value) is bool for value in third["gates"].values()) and
            third.get("decisive_scenarios") and
            third.get("reversal_fraction", 0) > .20,
            "Recorded v19 third-policy failure is missing or differs")
    return failed, third


def freeze(client) -> dict:
    """Pin all read-only evidence, then materialize the weighted task manifest."""
    parent = v17_parent(client)
    profile = parent["profile"]
    sealed = signal_manifest()
    require(sealed.get("selected_training_profile") == profile and
            sealed.get("selected_live_profile") == parent["selected_live_profile"] and
            sealed.get("v17_confirm_eval_id") == parent["v17_eval_id"] and
            sealed.get("v17_confirm_report_sha256") == parent["v17_report_sha256"] and
            sealed.get("v17_promotion_passed") is parent["v17_promotion_passed"] and
            sealed.get("experimental_parent") is
                parent["v17_experimental_training_parent"] and
            sealed.get("v17_candidate_foul_rate") ==
                parent["v17_candidate_foul_rate"] and
            sealed.get("v17_fixed_foul_rate") == parent["v17_fixed_foul_rate"] and
            sealed.get("v17_foul_rate_gap") == parent["v17_foul_rate_gap"] and
            sealed.get("experimental_parent_gate", {}).get("passed") is
                parent["experimental_parent_gate"]["passed"],
            "Sealed signal training parent differs from replayed v17 outcome")
    require_submission_ready("full1608", profile)
    from diverse_collection_v18_signal_paid import report as paid_signal_report
    signal = paid_signal_report(profile)
    require(signal.get("eval_id") and signal.get("bench_id") and
            signal.get("profile") == profile and
            signal.get("mode") == "full1608" and
            signal["summary"].get("signal_gates_pass") is False,
            "Original v18 native screen must retain its recorded failure")
    regrade = regraded_signal(profile, signal["eval_id"], signal["summary"])
    require(regrade["all_gates_pass"] is True,
            "V19 dual-reward exact-prompt signal regrade failed")
    qualified = qualified_from_regrade(regrade)
    alignment, third_policy = _alignment_audits(profile, signal, regrade)
    curriculum = generate_manifest(qualified)
    train_rows = [r for r in curriculum["rows"] if r["split"] == "train"]
    screen_rows = regrade["per_state"]
    qualified_anchors = sum(r["eligible_joint_signal"] for r in screen_rows
                            if r["split"] == "train" and r["bucket"] == "anchor")
    repeats = regrade["qualified_repeats"]
    estimated = ((repeats * len(qualified) + qualified_anchors) /
                 (474 + (repeats - 1) * len(qualified)))
    require(len(train_rows) == 474 and estimated >= .30 and
            abs(estimated - regrade["weighted_eligible_fraction"])
            <= 1e-6,
            "V19 dual-reward weighted 474-state curriculum missed 30% signal")
    receipt = {**parent, "organization": ORG, "project_id": PROJECT_ID,
               "model": MODEL, "signal_bench_id": signal["bench_id"],
               "signal_eval_id": signal["eval_id"],
               "signal_manifest_sha256": _sha(SIGNAL_MANIFEST.read_bytes()),
               "signal_report_sha256": _sha(_canonical(signal)),
               "regrading_report_sha256": _sha(_canonical(regrade)),
               "alignment_report_sha256": _sha(_canonical(alignment)),
               "third_policy_report_sha256": _sha(_canonical(third_policy)),
               "native_export_sha256": _sha((ROOT / f".trajectory-v18-full1608-{profile}-native.jsonl").read_bytes()),
               "curriculum_sha256": _sha(_canonical(curriculum)),
               "weighted_eligible_fraction": round(estimated, 6),
               "original_v18_signal_gates_pass": False,
               "original_v18_reward_alignment_gate_pass": False,
               "revised_dual_reward_gate_pass": True,
               "independent_third_policy_gate_pass": False,
               "experimental_training_only": True,
               "promotion_eligible_without_full_game_evaluation": False,
               "third_policy_reversal_fraction": third_policy["reversal_fraction"],
               "qualified_repeats": repeats,
               "qualifying_hard_or_rare_states": len(qualified),
               "qualified_anchors": qualified_anchors,
               "options_sha256": options_sha256()}
    if GATE_RECEIPT.is_file():
        old = json.loads(GATE_RECEIPT.read_text())
        pinned_files = ((MANIFEST_PATH, "curriculum_sha256"),
                        (SIGNAL_REPORT, "signal_report_sha256"),
                        (REGRADING_REPORT, "regrading_report_sha256"),
                        (ALIGNMENT_REPORT, "alignment_report_sha256"),
                        (THIRD_POLICY_REPORT, "third_policy_report_sha256"))
        require(old == receipt and all(
                    path.is_file() and _sha(path.read_bytes()) == receipt[key]
                    for path, key in pinned_files),
                "Existing v19 training gate receipt differs; inspect before refreezing")
        return receipt
    _atomic_bytes(MANIFEST_PATH, _canonical(curriculum))
    _atomic_bytes(SIGNAL_REPORT, _canonical(signal))
    _atomic_bytes(REGRADING_REPORT, _canonical(regrade))
    _atomic_bytes(ALIGNMENT_REPORT, _canonical(alignment))
    _atomic_bytes(THIRD_POLICY_REPORT, _canonical(third_policy))
    _atomic_bytes(GATE_RECEIPT, _canonical(receipt))
    manifest.cache_clear()
    manifest()
    return receipt


def _atomic_bytes(path: Path, raw: bytes) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, path)


def read_receipt() -> dict:
    require(GATE_RECEIPT.is_file() and MANIFEST_PATH.is_file() and
            SIGNAL_REPORT.is_file() and REGRADING_REPORT.is_file() and
            ALIGNMENT_REPORT.is_file() and THIRD_POLICY_REPORT.is_file(),
            "V19 signal, regrade, independent audit and curriculum are not frozen")
    saved = json.loads(GATE_RECEIPT.read_text())
    for path, key in ((MANIFEST_PATH, "curriculum_sha256"),
                      (SIGNAL_REPORT, "signal_report_sha256"),
                      (REGRADING_REPORT, "regrading_report_sha256"),
                      (ALIGNMENT_REPORT, "alignment_report_sha256"),
                      (THIRD_POLICY_REPORT, "third_policy_report_sha256")):
        require(_sha(path.read_bytes()) == saved.get(key),
                f"Pinned v18 gate file changed: {path.name}")
    require(saved.get("signal_manifest_sha256") == _sha(SIGNAL_MANIFEST.read_bytes()) and
            saved.get("options_sha256") == options_sha256() and
            saved.get("organization") == ORG and saved.get("project_id") == PROJECT_ID and
            saved.get("model") == MODEL,
            "V19 training identity differs from frozen source")
    signal = json.loads(SIGNAL_REPORT.read_text())
    regrade = json.loads(REGRADING_REPORT.read_text())
    alignment = json.loads(ALIGNMENT_REPORT.read_text())
    third = json.loads(THIRD_POLICY_REPORT.read_text())
    curriculum = manifest()
    native_export = ROOT / f".trajectory-v18-full1608-{saved['profile']}-native.jsonl"
    require(signal.get("eval_id") == saved.get("signal_eval_id") and
            signal.get("profile") == saved.get("profile") and
            signal["summary"].get("signal_gates_pass") is False and
            regrade.get("source_eval_id") == saved.get("signal_eval_id") and
            regrade.get("all_gates_pass") is True and
            ALT_OUTCOMES.is_file() and
            _sha(ALT_OUTCOMES.read_bytes()) ==
                regrade.get("alternate_outcomes_sha256") and
            set(curriculum["qualified_signal_keys"]) ==
            qualified_from_regrade(regrade) and
            native_export.is_file() and
            _sha(native_export.read_bytes()) == saved.get("native_export_sha256") and
            alignment.get("source_eval_id") == saved.get("signal_eval_id") and
            alignment.get("profile") == saved.get("profile") and
            alignment.get("reward_alignment_gate_pass") is False and
            third.get("source_eval_id") == saved.get("signal_eval_id") and
            third.get("profile") == saved.get("profile") and
            third.get("third_policy_gate_pass") is False and
            saved.get("experimental_training_only") is True and
            saved.get("promotion_eligible_without_full_game_evaluation") is False,
            "Frozen v19 native signal or independent audit identity changed")
    return saved


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v19-exploratory-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def projected_cost(unit: Decimal, train_effective_unit: Decimal) -> dict:
    require(unit > 0 and train_effective_unit > 0 and
            PRICE_PAD * unit >= train_effective_unit,
            "Observed train-specific rate exceeds the native three-times price pad")
    cost = (PRICE_PAD * unit * (ATTEMPT_ALLOWANCE + VAL_ATTEMPT_ALLOWANCE +
                                 DIAGNOSTIC_ATTEMPT_ALLOWANCE) +
            OPTIMIZER_ALLOWANCE)
    require(cost <= STAGE_CAP,
            f"V19 experimental pilot projection {cost} exceeds {STAGE_CAP}-credit stage cap")
    return {"native_unit_credits": str(unit),
            "old_train_effective_unit_credits": str(train_effective_unit),
            "price_pad": str(PRICE_PAD),
            "train_attempt_allowance": ATTEMPT_ALLOWANCE,
            "validation_attempt_allowance": VAL_ATTEMPT_ALLOWANCE,
            "diagnostic_attempt_allowance": DIAGNOSTIC_ATTEMPT_ALLOWANCE,
            "optimizer_allowance_credits": str(OPTIMIZER_ALLOWANCE),
            "projected_stage_credits": str(cost),
            "stage_cap_credits": str(STAGE_CAP),
            "provider_dollar_or_rollout_autostop": False}


def paid_preflight(client, wallet: str | None, wallet_at: str | None,
                   *, wallet_waiver: bool = False) -> dict:
    if wallet_waiver:
        require(wallet is None and wallet_at is None,
                "--wallet-waiver must not be combined with a wallet quote")
    else:
        require(wallet is not None and wallet_at is not None,
                "Provider --wallet-balance and --wallet-checked-at are required")
    receipt = read_receipt()
    parent = v17_parent(client)
    require(all(receipt.get(key) == value for key, value in parent.items()),
            "Frozen v18 parent differs from completed v17 decision")
    require_submission_ready("full1608", receipt["profile"])
    first_bill, pilot_bill = budget_v16.reconciled_pilot_bill(
        client, budget_v16.read_state())
    if wallet_waiver:
        balance = wallet_mode = drift = None
    else:
        balance, wallet_mode, drift = guarded_wallet(
            client, wallet, wallet_at, first_gate_posted_bill=first_bill,
            pilot_training_posted_bill=pilot_bill, protected_floor=PROTECTED_FLOOR)
    # The native report was fully replayed at freeze; provider identities and
    # posted bills are checked again immediately before each paid mutation.
    signal_run = client.evals.runs.retrieve(receipt["signal_eval_id"])
    signal_progress = client.evals.runs.progress(receipt["signal_eval_id"])
    require(signal_run.status == "completed" and
            signal_run.agent_id == PROJECT_ID and
            signal_run.bench_id == receipt["signal_bench_id"] and
            signal_run.parent_checkpoint_id == receipt["parent_checkpoint_id"] and
            signal_progress.terminal_rollouts ==
            signal_progress.total_rollouts == 1608 and
            signal_progress.remaining_rollouts == 0 and
            signal_progress.live is not None and
            signal_progress.live.scored_rollouts == 1608 and
            signal_progress.live.failed_rollouts == 0,
            "Decisive signal eval no longer matches native evidence")
    _, by_run = posted_costs(client)
    screen_bill = amount(by_run.get(receipt["signal_eval_id"], 0))
    old_pilot_bill = amount(by_run.get(OLD_PILOT_ID, 0))
    old_continuation_bill = amount(by_run.get(OLD_CONTINUATION_ID, 0))
    require(old_pilot_bill > 0 and old_continuation_bill > 0,
            "Prior train-specific bills must post before v19 RL")
    # Native screen billing is asynchronous. Its full five-credit hold stays
    # protected in the wallet floor, so a completed/replayed screen may lead
    # to this stage while its charge is pending. The old train bill still
    # supplies an observed train-specific effective-rate check.
    require(screen_bill <= Decimal("5"),
            "Posted decisive screen bill exceeded its protected five-credit hold")
    native_unit = max(MAX_OBSERVED_DIAGNOSTIC_UNIT,
                      screen_bill / Decimal(1608))
    old_train_effective = old_pilot_bill / Decimal(267)
    cost = projected_cost(native_unit, old_train_effective)
    require(old_continuation_bill + STAGE_CAP <= TRAINING_ENVELOPE,
            "V19 pilot plus prior continuation exceeds protected 100-credit train envelope")
    if not wallet_waiver:
        guarded_wallet(client, wallet, wallet_at,
                       first_gate_posted_bill=first_bill,
                       pilot_training_posted_bill=pilot_bill,
                       protected_floor=PROTECTED_FLOOR)
    return {"signal_eval_id": receipt["signal_eval_id"],
            "wallet_balance_credits": None if wallet_waiver else str(balance),
            "wallet_checked_at": None if wallet_waiver else wallet_at,
            "wallet_mode": "user_waived" if wallet_waiver else wallet_mode,
            "posted_ledger_drift_since_snapshot_credits":
                None if wallet_waiver else str(drift),
            "user_waived_wallet_quote": wallet_waiver,
            "first_gate_posted_bill_credits": str(first_bill),
            "pilot_training_posted_bill_credits": str(pilot_bill),
            "protected_floor_credits": str(PROTECTED_FLOOR),
            "headroom_after_forward_holds_credits":
                None if wallet_waiver else str(balance - PROTECTED_FLOOR),
            "posted_signal_eval_credits": str(screen_bill),
            "signal_bill_status": "posted" if screen_bill > 0 else
                                  "pending_under_five_credit_hold",
            "posted_old_pilot_train_credits": str(old_pilot_bill),
            "posted_old_continuation_credits": str(old_continuation_bill),
            "training_envelope_credits": str(TRAINING_ENVELOPE),
            "stage_projection": cost,
            "posted_ledger_not_subtracted_twice": True}


def _mutation_budget_check(client, wallet: str | None, wallet_at: str | None,
                           budget: dict, *, wallet_waiver: bool) -> None:
    """Recheck the active budget evidence immediately before a paid mutation."""
    if not wallet_waiver:
        guarded_wallet(client, wallet, wallet_at,
                       first_gate_posted_bill=amount(budget["first_gate_posted_bill_credits"]),
                       pilot_training_posted_bill=amount(budget["pilot_training_posted_bill_credits"]),
                       protected_floor=PROTECTED_FLOOR)
        return
    first_bill, pilot_bill = budget_v16.reconciled_pilot_bill(
        client, budget_v16.read_state())
    require(str(first_bill) == budget["first_gate_posted_bill_credits"] and
            str(pilot_bill) == budget["pilot_training_posted_bill_credits"],
            "Reconciled prior bills changed before paid v19 mutation")
    _, by_run = posted_costs(client)
    screen_bill = amount(by_run.get(budget["signal_eval_id"], 0))
    old_pilot_bill = amount(by_run.get(OLD_PILOT_ID, 0))
    old_continuation_bill = amount(by_run.get(OLD_CONTINUATION_ID, 0))
    require(screen_bill <= Decimal("5") and old_pilot_bill > 0 and
            old_continuation_bill > 0 and
            old_continuation_bill + STAGE_CAP <= TRAINING_ENVELOPE,
            "Posted bills or protected training envelope changed before paid v19 mutation")
    projected_cost(max(MAX_OBSERVED_DIAGNOSTIC_UNIT,
                       screen_bill / Decimal(1608)),
                   old_pilot_bill / Decimal(267))


def _identity(receipt: dict) -> dict:
    spec = build_spec(receipt["profile"])
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "profile": receipt["profile"],
            "parent_checkpoint_id": receipt["parent_checkpoint_id"],
            "signal_eval_id": receipt["signal_eval_id"],
            "curriculum_sha256": receipt["curriculum_sha256"],
            "options_sha256": options_sha256(), "spec_name": spec.name,
            "runtime_sha256": staged_digest()}


def _key(action: str, identity: dict) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/v19-exploratory/{action}/{json.dumps(identity, sort_keys=True)}"))


def read_state(identity: dict) -> dict:
    saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
    for key, value in identity.items():
        require(saved.get(key, value) == value,
                f"Saved v19 pilot state differs in {key}")
    return {**identity, **saved}


def _save_state(saved: dict) -> None:
    _atomic_bytes(STATE, json.dumps(saved, sort_keys=True, indent=2).encode() + b"\n")


@contextmanager
def _lock():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def verify_uploaded(client, identity: dict, saved: dict) -> str:
    bench_id = saved.get("bench_id")
    require(bench_id, "Upload the v19 training spec first")
    local = build_spec(identity["profile"])
    remote = client.specs.retrieve(bench_id)
    require(remote.agent_id == PROJECT_ID and remote.name == local.name and
            remote.description == local.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Uploaded v19 training spec differs from frozen curriculum")
    expected = {(task.split, task.name): task for task in local.tasks}
    seen = set()
    runtimes = set()
    page = client.specs.tasks.list(bench_id, limit=200)
    while True:
        for task in page.items:
            key = (task.split, task.label)
            pinned = expected.get(key)
            require(pinned is not None and key not in seen and
                    task.run_command == pinned.run_command and
                    task.build_status == "ready" and task.runtime_id and
                    {tag.label for tag in task.task_categories or []} == set(pinned.tags),
                    f"Uploaded v18 task changed: {task.label}")
            seen.add(key)
            runtimes.add(task.runtime_id)
        if not page.has_more:
            break
        require(page.next_cursor, "V18 task pagination cursor missing")
        page = page.get_next_page()
    require(seen == set(expected) and len(runtimes) == 1,
            "Uploaded v18 curriculum has missing or mixed-runtime tasks")
    rows = [row for row in client.specs.runtimes.list(bench_id)
            if row.runtime_id in runtimes]
    require(len(rows) == 1 and rows[0].content_hash and
            saved.get("cloud_runtime_content_hash", rows[0].content_hash) ==
            rows[0].content_hash,
            "V18 cloud runtime content hash changed")
    return rows[0].content_hash


def verify_run(run, saved: dict) -> None:
    require(run.agent_id == PROJECT_ID and run.bench_id == saved["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == saved["parent_checkpoint_id"] and
            run.display_name == _display_name(saved) and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in options().items()),
            "Existing v19 training run differs from pinned request")


def _display_name(saved: dict) -> str:
    return (f"EXPERIMENTAL v19 dual-reward GSPO20 {saved['profile']} "
            f"{saved['signal_eval_id'][-8:]}")


def _existing_run(client, saved: dict):
    matches = [run for run in client.rl.runs.list(saved["bench_id"], limit=100)
               if run.display_name == _display_name(saved)]
    require(len(matches) <= 1, "Ambiguous duplicate v19 training runs")
    if matches:
        verify_run(matches[0], saved)
        return matches[0]
    return None


def _diagnostic_rows() -> dict[str, dict]:
    train = [row for row in manifest()["rows"] if row["split"] == "train"]
    return {f"{source}:{scenario}": next(
                row for row in train if row["source"] == source and
                row["scenario"] == scenario)
            for source, scenario in DIAGNOSTIC_SCENARIOS}


def audit_diagnostic(client, saved: dict) -> dict:
    cases = saved.get("diagnostics", {})
    rows = _diagnostic_rows()
    require(set(cases) == set(rows) and all(
                case.get("diagnostic_id") and case.get("submitted") is True
                for case in cases.values()),
            "V19 training-image phase diagnostics are missing")
    audited = []
    for key, row in rows.items():
        diagnostic_id = cases[key]["diagnostic_id"]
        require(client.diagnostics.get_status(diagnostic_id).status == "completed",
                f"V19 training-image diagnostic is unfinished: {key}")
        diagnostic = client.diagnostics.get_diagnostics(diagnostic_id)
        require(diagnostic.status == "completed" and not diagnostic.failure and
                diagnostic.base_model_slug == MODEL and
                len(diagnostic.tasks or []) == 1,
                f"V19 training-image diagnostic failed or changed model: {key}")
        item = diagnostic.tasks[0]
        require(item.status == "completed" and item.termination_reason == "ENV_DONE" and
                item.trajectory_id and not item.failure,
                f"V19 training-image diagnostic lacks native completion: {key}")
        state = pinned_state("train", row["source"], row["source_task_id"])
        detail = client.trajectories.retrieve(
            item.trajectory_id, include_steps=True, include_reward_components=True)
        require(detail.trajectory_id == item.trajectory_id and
                len(detail.steps or []) == 1 and not detail.steps[0].has_error and
                len(detail.reward_components or []) == 1,
                f"V19 training-image diagnostic lacks native actor reward: {key}")
        transcript = [{"role": msg.role, "content": msg.content}
                      for msg in detail.steps[0].messages or []]
        require(len(transcript) == 3 and transcript[:2] ==
                messages(state, saved["profile"]) and
                transcript[2]["role"] == "assistant" and
                isinstance(transcript[2]["content"], str),
                f"V18 diagnostic prompt differs from playable profile: {key}")
        component = detail.reward_components[0]
        expected = {"profile": saved["profile"], "split": "train",
                    "source": row["source"], "source_task_id": row["source_task_id"],
                    "repeat_index": 0, "scenario": state["scenario"],
                    "state_sha256": state["state_sha256"],
                    "prompt_sha256": prompt_sha256(state, saved["profile"]),
                    "manifest_sha256": saved["curriculum_sha256"]}
        explanation = json.loads(component.explanation)
        local_grade = grade_v19_response(transcript[2]["content"], state)
        local_summary = json.loads(json.dumps(local_grade.summary(), sort_keys=True))
        require(type(explanation) is dict and
                set(explanation) == set(expected) | set(local_summary) and
                all(explanation[key] == value for key, value in expected.items()) and
                all(explanation[key] == value for key, value in local_summary.items()),
                f"V19 dual reward diagnostic differs from physical replay: {key}")
        native = local_summary
        require(component.name == REWARD_NAME and
                math.isclose(float(item.reward), native["reward"], abs_tol=1e-6),
                f"V19 diagnostic reward differs from physical replay: {key}")
        audited.append({"case": key, "diagnostic_id": diagnostic_id,
                        "trajectory_id": item.trajectory_id,
                        "schema_valid": native["schema_valid"],
                        "first_shot_foul": bool(native["first_event"] and
                                                native["first_event"]["foul"]),
                        "reward": native["reward"], "scenario": state["scenario"],
                        "native_env_done": True,
                        "primary_outcome": native["continuation_outcome"],
                        "alternate_outcome": native["alternate_outcome"],
                        "native_dual_reward_replayed": True})
    return {"native_env_done": len(audited), "required": len(rows),
            "cases": audited}


def diagnose(client, wallet: str | None, wallet_at: str | None,
             *, wallet_waiver: bool = False) -> dict:
    budget = paid_preflight(client, wallet, wallet_at, wallet_waiver=wallet_waiver)
    receipt = read_receipt()
    identity = _identity(receipt)
    with _lock():
        saved = read_state(identity)
        rows = _diagnostic_rows()
        require(set(saved.get("diagnostics", {})) <= set(rows),
                "Saved diagnostic case is outside the frozen v18 phase set")
        if all(saved.get("diagnostics", {}).get(key, {}).get("diagnostic_id")
               for key in rows):
            return {**audit_diagnostic(client, saved), "existing": True,
                    "budget": budget}
        with tempfile.TemporaryDirectory(prefix="pool-v19-exploratory-diagnostic-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == identity["runtime_sha256"],
                    "Training runtime changed before native diagnostic")
            inference = {key: options()[key] for key in
                         ("reasoning_effort", "temperature", "top_p",
                          "max_output_tokens_per_turn",
                          "max_output_tokens_per_trajectory",
                          "max_turns_per_trajectory", "trajectory_timeout_seconds")}
            for key, row in rows.items():
                case = saved.setdefault("diagnostics", {}).setdefault(key, {})
                if case.get("diagnostic_id"):
                    continue
                require(not case.get("submitted"),
                        f"Unkeyed diagnostic receipt for {key}; inspect provider")
                task = task_spec(identity["profile"], row, 0).model_copy(
                    update={"runtime": DockerfileBuild("Dockerfile")})
                _mutation_budget_check(client, wallet, wallet_at, budget,
                                       wallet_waiver=wallet_waiver)
                case["submitted"] = True
                _save_state(saved)
                diagnostic = start_task_diagnostic(
                    client, task, agent_id=PROJECT_ID, root=root,
                    base_model_slug=MODEL, options=inference)
                case["diagnostic_id"] = diagnostic.benchmark_diagnostic_id
                _save_state(saved)
    return {"diagnostic_ids": {key: case["diagnostic_id"] for key, case in
                               saved["diagnostics"].items()},
            "submitted": True, "required": len(rows), "budget": budget}


def upload(client, wallet: str | None, wallet_at: str | None,
           *, wallet_waiver: bool = False) -> dict:
    budget = paid_preflight(client, wallet, wallet_at, wallet_waiver=wallet_waiver)
    receipt = read_receipt()
    identity = _identity(receipt)
    with _lock():
        saved = read_state(identity)
        audit_diagnostic(client, saved)
        if not saved.get("bench_id"):
            with tempfile.TemporaryDirectory(prefix="pool-v19-exploratory-upload-") as folder:
                root = stage_runtime(folder)
                require(runtime_digest(root) == identity["runtime_sha256"],
                        "V18 packaged runtime changed before upload")
                if saved.get("upload_operation_id"):
                    operation = get_operation(client, saved["upload_operation_id"])
                else:
                    _mutation_budget_check(client, wallet, wallet_at, budget,
                                           wallet_waiver=wallet_waiver)
                    operation = start_push(
                        client, build_spec(identity["profile"]),
                        agent_id=PROJECT_ID, root=root, build_images=True,
                        idempotency_key=_key("upload", identity))
                    saved["upload_operation_id"] = operation.id
                    _save_state(saved)
                result = operation.result(timeout=45 * 60)
                saved["bench_id"] = result.status.bench_id
                _save_state(saved)
        saved["cloud_runtime_content_hash"] = verify_uploaded(client, identity, saved)
        _save_state(saved)
    return {"bench_id": saved["bench_id"], "budget": budget,
            "url": PlatformLinks(ORG).spec(PROJECT_ID, saved["bench_id"])}


def submit(client, wallet: str | None, wallet_at: str | None,
           *, wallet_waiver: bool = False) -> dict:
    budget = paid_preflight(client, wallet, wallet_at, wallet_waiver=wallet_waiver)
    receipt = read_receipt()
    identity = _identity(receipt)
    with _lock():
        saved = read_state(identity)
        audit_diagnostic(client, saved)
        saved["cloud_runtime_content_hash"] = verify_uploaded(client, identity, saved)
        if saved.get("training_run_id"):
            run = client.rl.runs.retrieve(saved["training_run_id"])
            verify_run(run, saved)
            existing = True
        else:
            run = _existing_run(client, saved)
            if run is None:
                _mutation_budget_check(client, wallet, wallet_at, budget,
                                       wallet_waiver=wallet_waiver)
                run = client.rl.train(
                    bench_id=saved["bench_id"], base_model_slug=MODEL,
                    parent_checkpoint_id=saved["parent_checkpoint_id"],
                    options=options(), display_name=_display_name(saved),
                    idempotency_key=_key(f"train/{saved['bench_id']}", identity))
                saved["training_run_id"] = run.training_run_id
                existing = False
            else:
                saved["training_run_id"] = run.training_run_id
                existing = True
            saved["budget_at_submit"] = budget
            _save_state(saved)
    return {"training_run_id": saved["training_run_id"], "existing": existing,
            "url": PlatformLinks(ORG).training(saved["training_run_id"]),
            "budget": budget, "cloud_detached": True,
            "experimental_training_only": True,
            "independent_third_policy_gate_pass": False,
            "promotion_requires_heldout_full_games": True,
            "provider_dollar_or_rollout_autostop": False}


def status(client) -> dict:
    receipt = read_receipt()
    saved = read_state(_identity(receipt))
    run_id = saved.get("training_run_id")
    if not run_id:
        return {"spec_uploaded": bool(saved.get("bench_id")),
                "diagnostic_ids": {key: case.get("diagnostic_id") for key, case in
                                   saved.get("diagnostics", {}).items()},
                "diagnostic_required": len(DIAGNOSTIC_SCENARIOS),
                "training_submitted": False}
    run = client.rl.runs.retrieve(run_id)
    verify_run(run, saved)
    progress = client.rl.runs.progress(run_id)
    attempts = list(client.trajectories.list(training_run_id=run_id, limit=200))
    _, bills = posted_costs(client)
    posted = amount(bills.get(run_id, 0))
    limit_breached = len(attempts) > ATTEMPT_ALLOWANCE or posted > STAGE_CAP
    return {"training_run_id": run_id, "status": run.status,
            "completed_steps": progress.completed_steps,
            "total_steps": progress.total_steps,
            "observed_trajectory_rows": len(attempts),
            "trajectory_statuses": dict(Counter(item.status for item in attempts)),
            "posted_bill_credits": str(posted),
            "posted_bill_may_lag": True,
            "planning_limit_breached": limit_breached,
            "provider_dollar_or_rollout_autostop": False,
            "url": PlatformLinks(ORG).training(run_id)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "freeze", "preflight",
                                            "diagnose", "audit-diagnostic",
                                            "upload", "submit", "status"))
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at")
    parser.add_argument("--wallet-waiver", action="store_true",
                        help="Use the user's explicit wallet-quote waiver; balance and headroom are unknown")
    args = parser.parse_args()
    if args.wallet_waiver:
        require(args.command in {"preflight", "diagnose", "upload", "submit"},
                "--wallet-waiver applies only to paid preflight and mutation commands")
    if args.command == "plan":
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return
    if args.command in {"diagnose", "upload", "submit"}:
        require(args.paid, "Paid cloud mutation requires explicit --paid")
    client = checked_client()
    if args.command == "freeze":
        result = freeze(client)
    elif args.command == "preflight":
        result = {**paid_preflight(client, args.wallet_balance, args.wallet_checked_at,
                                  wallet_waiver=args.wallet_waiver),
                  "no_cloud_resource_created": True}
    elif args.command == "diagnose":
        result = diagnose(client, args.wallet_balance, args.wallet_checked_at,
                          wallet_waiver=args.wallet_waiver)
    elif args.command == "audit-diagnostic":
        result = audit_diagnostic(client, read_state(_identity(read_receipt())))
    elif args.command == "upload":
        result = upload(client, args.wallet_balance, args.wallet_checked_at,
                        wallet_waiver=args.wallet_waiver)
    elif args.command == "submit":
        result = submit(client, args.wallet_balance, args.wallet_checked_at,
                        wallet_waiver=args.wallet_waiver)
    else:
        result = status(client)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
