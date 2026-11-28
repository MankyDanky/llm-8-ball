"""Offline-plannable, bounded GPT/Claude versus step49/candidate comparison.

Paid commands are explicit. Four 24-game evaluations use identical new racks,
seats, v14 observation, v3 shot controls, and physical rules. The 31-credit
hold is a planning ceiling; Trajectory has no provider dollar auto-stop.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              STEP49_DEPLOYMENT_ID, checked_client,
                              posted_costs, verify_deployment as verify_step49)
from diverse_collection_v3_pilot import PROJECT_ID, amount, fresh_wallet, require
from diverse_collection_v4_continuation import (
    PILOT_STEP10_CHECKPOINT_ID as V4_PARENT_CHECKPOINT_ID,
    STATE as V4_CONTINUATION_STATE,
    STEPS as V4_CONTINUATION_STEPS,
    TEST_STATES as V4_HELDOUT_STATES,
    verify_continuation_run,
)
from hybrid_checkpoint_gate_v14_run import (PILOT_ID, REPORT as GATE_REPORT,
                                             STAGE_CAPS as V14_STAGE_CAPS,
                                             STATE as GATE_STATE)
from hybrid_checkpoint_gate_v14.report import promotion_summary
from hybrid_checkpoint_gate_v14.spec import OPTIONS as GATE_OPTIONS
from hybrid_continuation_gate_v16.report import (
    promotion_summary as v4_promotion_summary,
    read_run as read_v4_game_gate,
)
from hybrid_continuation_gate_v16_run import (
    HOLDS as V16_HOLDS, NON_EVAL_HOLDS, PILOT_RECONCILIATION_MIN_SECONDS,
    LIVE_PROTOCOL_GATE_HOLD, PILOT_TRAINING_TAIL_RESERVE,
    PILOT_UNPOSTED_RESERVE,
    SEEDED_V5_MINI_SCREEN_HOLD, WALLET_ANCHOR,
    STAGE_CAPS as V16_STAGE_CAPS,
    V5_SCREEN_ALLOWANCE,
)
from hybrid_external_match_v15.harness import CHECKPOINT_ENV, DEPLOYMENT_ENV
from hybrid_external_match_v15.openings import (BASE, SHA256 as OPENINGS_SHA256,
                                                audit_prior_openings, identities,
                                                verify_openings)
from hybrid_external_match_v15.packaging import runtime_digest, stage_runtime
from hybrid_external_match_v15.report import (GAME_COUNT, audit_case, compare_arms,
                                              read_run, task_map)
from hybrid_external_match_v15.spec import MODELS, OPTIONS, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-hybrid-external-v15-state.json"
REPORT = ROOT / "hybrid_external_v15_report.json"
V4_GATE_STATE = ROOT / ".trajectory-hybrid-continuation-gate-v16-state.json"
V4_GATE_REPORT = ROOT / "hybrid_continuation_gate_v16_confirm_report.json"
PILOT_STEP10_CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
V4_CONTINUATION_ID = "trn_9ed4c854167c4ebfa5bcb15b7c52bcfd"
EXPECTED_RUNTIME = "eda89047e3ccf82a236d16e951a29d015fa0d1427fa19e56bb377001d2e6c6dc"
HISTORICAL_MINIMAL_100 = {
    "claude": Decimal("8.079910139466666"),
    "gpt": Decimal("5.8036153999166675"),
}
HISTORICAL_MINIMAL_RUNS = {
    "claude": "evr_0bcc3a1b53dd4f01b1f6688e069d19d6",
    "gpt": "evr_03230d00180740d78e910745de26f821",
}
PRICE_MULTIPLIER = Decimal("3")
EVAL_CAP = Decimal("21")
DIAGNOSTIC_CAP = Decimal("2")
UPLOAD_CAP = Decimal("2")
DEPLOYMENT_RESERVE = Decimal("2")
WITHIN_HOLD_MARGIN = Decimal("4")
DIRECT_HOLD = sum((EVAL_CAP, DIAGNOSTIC_CAP, UPLOAD_CAP,
                   DEPLOYMENT_RESERVE, WITHIN_HOLD_MARGIN), Decimal(0))
# The 150-credit margin stays protected. The completed pilot's 70-credit
# allowance becomes a one-credit tail only after its terminal run and bill
# reconcile with the first game's gate bills in two stable observations.
# The separate v14/v16 gate holds and both v5 screen holds are calculated
# from pinned receipts and current posted bills in ``protected_holds`` below.
OTHER_HOLDS = NON_EVAL_HOLDS
DIAGNOSTIC_CASES = {0: ("post", BASE["post"], 0),
                    1: ("break", BASE["break"], 1)}
require(DIRECT_HOLD == Decimal("31") and GAME_COUNT == 24 and
        len(identities()) == GAME_COUNT and
        sum(V14_STAGE_CAPS.values(), Decimal(0)) == Decimal("69") and
        sum(V16_STAGE_CAPS.values(), Decimal(0)) == Decimal("66") and
        OTHER_HOLDS == Decimal("409.3128") and
        V5_SCREEN_ALLOWANCE == Decimal("2") and
        SEEDED_V5_MINI_SCREEN_HOLD == Decimal("2"),
        "External match allocation changed")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def local_runtime() -> str:
    require(len(verify_openings()) == 12 and audit_prior_openings() >= 1000,
            "Independent physical fixtures changed")
    with tempfile.TemporaryDirectory(prefix="pool-v15-external-plan-") as folder:
        digest = runtime_digest(stage_runtime(folder))
    require(digest == EXPECTED_RUNTIME,
            f"External match runtime changed: {digest}")
    return digest


def candidate_identity(kind: str, checkpoint_id: str | None,
                       deployment_id: str | None,
                       training_run_id: str | None) -> dict:
    if kind == "pilot":
        require(checkpoint_id in (None, PILOT_STEP10_CHECKPOINT_ID) and
                training_run_id in (None, PILOT_ID),
                "Pilot arm must use the selected step-10 checkpoint")
        checkpoint_id, training_run_id = PILOT_STEP10_CHECKPOINT_ID, PILOT_ID
    elif kind == "v4":
        require(checkpoint_id and deployment_id and
                training_run_id in (None, V4_CONTINUATION_ID),
                "V4 continuation arm needs an explicit checkpoint and deployment "
                "from its pinned training run")
        training_run_id = V4_CONTINUATION_ID
    elif kind == "v5":
        require(checkpoint_id and deployment_id and training_run_id,
                "V5 arm needs explicit checkpoint, deployment, and training IDs")
    else:
        raise ValueError("Candidate kind must be pilot, v4, or v5")
    return {"candidate_kind": kind, "candidate_checkpoint_id": checkpoint_id,
            "candidate_deployment_id": deployment_id,
            "candidate_training_run_id": training_run_id}


def plan(candidate: dict) -> dict:
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "runtime_sha256": local_runtime(),
            "openings_sha256": OPENINGS_SHA256,
            "fresh_racks": 12, "post_break_racks": 6, "varied_break_racks": 6,
            "games_per_arm_model": GAME_COUNT,
            "arms": {"step49": {"checkpoint_id": SOURCE_CHECKPOINT_ID,
                                 "deployment_id": STEP49_DEPLOYMENT_ID},
                     "candidate": candidate},
            "external_models": MODELS, "eval_options": OPTIONS,
            "full_match_count": 4, "full_games_total": GAME_COUNT * 4,
            "historical_minimal_100_game_bills":
                {key: str(value) for key, value in HISTORICAL_MINIMAL_100.items()},
            "historical_3x_four_eval_projection_credits": str(
                PRICE_MULTIPLIER * 2 * Decimal(GAME_COUNT) / 100 *
                sum(HISTORICAL_MINIMAL_100.values(), Decimal(0))),
            "caps_credits": {"evaluations": str(EVAL_CAP),
                             "eight_diagnostics": str(DIAGNOSTIC_CAP),
                             "two_spec_uploads": str(UPLOAD_CAP),
                             "deployment_inference": str(DEPLOYMENT_RESERVE),
                             "within_hold_margin": str(WITHIN_HOLD_MARGIN),
                             "total": str(DIRECT_HOLD)},
            "provider_dollar_autostop": False,
            "independent_same_candidate_game_gate_required_for_promotion": True,
            "v4_paid_preflight_requires_passed_fresh_rack_v16_gate":
                candidate["candidate_kind"] == "v4",
            "v5_paid_preflight_blocked_without_independent_game_gate":
                candidate["candidate_kind"] == "v5",
            "protected_non_evaluation_holds_credits": str(OTHER_HOLDS),
            "exact_live_protocol_game_gate_hold_credits":
                str(LIVE_PROTOCOL_GATE_HOLD),
            "completed_pilot_hold_released_only_after_stable_bill": True,
            "v14_game_gate_stage_caps_credits":
                {key: str(value) for key, value in V14_STAGE_CAPS.items()},
            "v16_game_gate_stage_caps_credits":
                {key: str(value) for key, value in V16_STAGE_CAPS.items()},
            "separate_v5_screen_allowance_credits": str(V5_SCREEN_ALLOWANCE),
            "seeded_v5_mini_screen_hold_credits":
                str(SEEDED_V5_MINI_SCREEN_HOLD),
            "requires_candidate_deployment_id": not bool(
                candidate["candidate_deployment_id"]),
            "no_cloud_resource_created": True}


def read_state() -> dict:
    saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(isinstance(saved, dict), "External match state is malformed")
    return saved


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def key(operation: str, identity: dict) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/external-v15/{json.dumps(identity, sort_keys=True)}/"
                     f"{operation}"))


def pin_state(saved: dict, candidate: dict) -> dict:
    identity = {"organization": ORG, "project_id": PROJECT_ID,
                "model": MODEL, "runtime_sha256": local_runtime(),
                "openings_sha256": OPENINGS_SHA256,
                "step49_checkpoint_id": SOURCE_CHECKPOINT_ID,
                "step49_deployment_id": STEP49_DEPLOYMENT_ID,
                **candidate}
    for name, value in identity.items():
        require(saved.get(name, value) == value,
                f"External match state is pinned to another {name}")
    saved.update(identity)
    return identity


def verify_candidate(client, candidate: dict) -> int:
    verify_step49(client, PROJECT_ID)
    checkpoint_id = candidate["candidate_checkpoint_id"]
    deployment_id = candidate["candidate_deployment_id"]
    run_id = candidate["candidate_training_run_id"]
    require(deployment_id and checkpoint_id != SOURCE_CHECKPOINT_ID and
            deployment_id != STEP49_DEPLOYMENT_ID,
            "Candidate needs a distinct deployed checkpoint")
    run = client.rl.runs.retrieve(run_id)
    progress = client.rl.runs.progress(run_id)
    matches = [item for item in client.rl.checkpoints.list(run_id)
               if item.checkpoint_id == checkpoint_id]
    require(run.training_run_id == run_id and run.agent_id == PROJECT_ID and
            run.base_model_slug == MODEL and run.status == "succeeded" and
            len(matches) == 1 and matches[0].training_run_id == run_id and
            matches[0].base_model_slug == MODEL and
            matches[0].is_deployable and
            type(matches[0].step_index) is int and
            matches[0].step_index >= 1 and
            progress.completed_steps >= matches[0].step_index and
            client.rl.checkpoints.retrieve(
                run_id, step_index=matches[0].step_index).checkpoint_id ==
            checkpoint_id,
            "Candidate is not a completed optimizer checkpoint in this project")
    if candidate["candidate_kind"] == "pilot":
        require(run_id == PILOT_ID and matches[0].step_index == 10 and
                checkpoint_id == PILOT_STEP10_CHECKPOINT_ID,
                "Pilot candidate identity changed")
    elif candidate["candidate_kind"] == "v4":
        require(run_id == V4_CONTINUATION_ID and
                run.parent_checkpoint_id == V4_PARENT_CHECKPOINT_ID and
                progress.total_steps == V4_CONTINUATION_STEPS and
                progress.completed_steps == V4_CONTINUATION_STEPS and
                matches[0].step_index in (10, V4_CONTINUATION_STEPS),
                "V4 candidate is not an optimizer checkpoint of the completed "
                "pilot-step-10 continuation")
        receipt = json.loads(V4_CONTINUATION_STATE.read_text())
        require(receipt.get("training_run_id") == V4_CONTINUATION_ID and
                receipt.get("pilot_checkpoint_id") == V4_PARENT_CHECKPOINT_ID and
                receipt.get("project_id") == PROJECT_ID and
                receipt.get("model") == MODEL and receipt.get("bench_id") and
                receipt.get("screen_eval_id"),
                "Pinned v4 continuation receipt is missing or changed")
        verify_continuation_run(
            run, {"bench_id": receipt["bench_id"],
                  "eval_id": receipt["screen_eval_id"]})
        heldout = list(client.rl.rewards.list_held_out_rewards(run_id))
        require(sorted(row.step for row in heldout) ==
                [0, 10, V4_CONTINUATION_STEPS] and
                all(row.round_completed is True and
                    row.expected_samples == V4_HELDOUT_STATES and
                    row.completed_samples == V4_HELDOUT_STATES and
                    row.failed_samples == 0 and row.cancelled_samples == 0
                    for row in heldout),
                "V4 continuation held-out validation is incomplete")
    deployment = client.deployments.retrieve(deployment_id)
    require(deployment.status == "DEPLOYED" and
            deployment.deployment_id == deployment_id and
            deployment.agent_id == PROJECT_ID and
            deployment.checkpoint_id == checkpoint_id and
            deployment.base_model_slug == MODEL and
            deployment.role == "test" and deployment.test_model_slug,
            "Candidate deployment differs from selected Qwen weights")
    return matches[0].step_index


def require_completed_v14(client, by_run: dict) -> str:
    saved = json.loads(GATE_STATE.read_text())
    record = saved.get("reports", {}).get("confirm", {})
    path = GATE_REPORT["confirm"]
    require(path.is_file() and record.get("sha256") == _sha(path.read_bytes()),
            "Complete v14 gate report is required before external spending")
    report = json.loads(path.read_text())
    require(report.get("promotion") ==
            promotion_summary(report.get("rows", []), stage="confirm"),
            "V14 confirmation promotion summary differs from its native games")
    require(report["promotion"]["predeclared_checkpoint_promotion_gate"]
                ["passed"] is True,
            "V14 confirmation did not pass its predeclared promotion gate")
    run_id = record.get("eval_id")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    require(report.get("run_id") == run_id and
            report.get("candidate_checkpoint_id") ==
            saved.get("candidate_checkpoint_id") and
            report.get("bench_id") ==
            saved.get("specs", {}).get("confirm", {}).get("bench_id") and
            report.get("native_env_done") == 200 and
            report.get("failed_rollouts") == 0 and
            len(report.get("rows", [])) == 200 and
            run.status == "completed" and run.agent_id == PROJECT_ID and
            run.bench_id == report["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == report["candidate_checkpoint_id"] and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in GATE_OPTIONS.items()) and
            progress.total_rollouts == 200 and
            progress.terminal_rollouts == 200 and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == 200 and live.failed_rollouts == 0 and
            amount(by_run.get(run_id, 0)) > 0,
            "V14 confirmation must complete and post a bill")
    return run_id


def require_completed_v4_game_gate(client, by_run: dict,
                                   checkpoint_id: str,
                                   checkpoint_step: int) -> str:
    """Reaudit the fresh-rack v16 confirmation before any paid external match."""
    require(V4_GATE_STATE.is_file() and V4_GATE_REPORT.is_file(),
            "V4 comparison requires its same-candidate full-game gate receipt")
    saved = json.loads(V4_GATE_STATE.read_text())
    record = saved.get("reports", {}).get("confirm", {})
    evaluation = saved.get("evals", {}).get("confirm", {})
    spec = saved.get("specs", {}).get("confirm", {})
    report_raw = V4_GATE_REPORT.read_bytes()
    require(saved.get("organization") == ORG and
            saved.get("project_id") == PROJECT_ID and
            saved.get("model") == MODEL and
            saved.get("training_run_id") == V4_CONTINUATION_ID and
            saved.get("candidate_training_id") == V4_CONTINUATION_ID and
            checkpoint_step in (10, V4_CONTINUATION_STEPS) and
            saved.get("candidate_step") == checkpoint_step and
            saved.get("candidate_checkpoint_id") == checkpoint_id and
            record.get("checkpoint_id") == checkpoint_id and
            evaluation.get("checkpoint_id") == checkpoint_id and
            record.get("eval_id") and
            record.get("eval_id") == evaluation.get("eval_id") and
            record.get("sha256") == _sha(report_raw) and
            spec.get("bench_id") and spec.get("cloud_runtime_content_hash"),
            "V4 game gate receipt does not bind this exact checkpoint and run")
    report = json.loads(report_raw)
    require(report.get("run_id") == record["eval_id"] and
            report.get("bench_id") == spec["bench_id"] and
            report.get("candidate_checkpoint_id") == checkpoint_id and
            report.get("runtime_content_hash") ==
            spec["cloud_runtime_content_hash"] and
            report.get("native_env_done") == 200 and
            report.get("failed_rollouts") == 0 and
            len(report.get("rows", [])) == 200 and
            report.get("promotion") ==
            v4_promotion_summary(report["rows"], stage="confirm") and
            report["promotion"]["predeclared_checkpoint_promotion_gate"]
                ["passed"] is True and
            amount(by_run.get(record["eval_id"], 0)) > 0,
            "V4 same-candidate full-game confirmation is incomplete, unbilled, "
            "or did not pass its predeclared gate")
    fresh = read_v4_game_gate(
        client, spec["bench_id"], record["eval_id"], stage="confirm",
        candidate_checkpoint_id=checkpoint_id,
        expected_runtime_hash=spec["cloud_runtime_content_hash"])
    require(json.loads(json.dumps(fresh)) == report,
            "V4 game gate report differs from fresh native physical replay")
    return record["eval_id"]


def gate_remaining_hold(state_path: Path, stage_caps: dict[str, Decimal],
                        by_run: dict) -> dict:
    """Reserve every unbilled stage; credit only bills tied to pinned run IDs."""
    saved = json.loads(state_path.read_text()) if state_path.is_file() else {}
    require(isinstance(saved, dict), "Game gate state must be an object")
    stage_remaining = dict(stage_caps)
    identified = {}
    used_ids = set()
    for stage, cap in stage_caps.items():
        if stage == "diagnostic":
            ids = [row.get("diagnostic_id") for row in
                   saved.get("diagnostics", {}).values()]
        elif stage in ("submit-dev", "submit-confirm"):
            phase = "dev" if stage == "submit-dev" else "confirm"
            row = saved.get("evals", {}).get(phase, {})
            run_id = row.get("eval_id")
            require(not run_id or
                    (row.get("checkpoint_id") ==
                     saved.get("candidate_checkpoint_id") and
                     saved.get("specs", {}).get(phase, {}).get("bench_id")),
                    "Game gate bill ID is not pinned to its checkpoint and spec")
            ids = [run_id]
        else:
            ids = []  # Build/upload charges have no trusted run-level bill ID.
        posted = Decimal(0)
        for resource_id in ids:
            if not resource_id:
                continue
            require(resource_id not in used_ids,
                    "Game gate billing ID occurs in multiple stages")
            used_ids.add(resource_id)
            bill = amount(by_run.get(resource_id, 0))
            require(bill >= 0, "Game gate bill cannot be negative")
            if bill > 0:
                identified[resource_id] = str(bill)
                posted += bill
        require(posted <= cap,
                f"Game gate {stage} bill exceeded its protected stage cap")
        stage_remaining[stage] = cap - posted
    return {"stage_remaining_credits":
                {stage: str(value) for stage, value in stage_remaining.items()},
            "identified_posted_bills_credits": identified,
            "remaining_credits": str(sum(stage_remaining.values(), Decimal(0)))}


def stable_v14_bill_tail(by_run: dict, *, now: datetime | None = None) -> bool:
    """Release the first gate's stage cap only after two stable observations."""
    if not V4_GATE_STATE.is_file() or not GATE_STATE.is_file():
        return False
    saved = json.loads(V4_GATE_STATE.read_text())
    rows = saved.get("pilot_bill_observations", [])
    if not isinstance(rows, list) or len(rows) != 2:
        return False
    first, second = rows
    keys = ("pilot_training_run_id", "pilot_training_posted_bill_credits",
            "first_gate_confirm_eval_id", "first_gate_report_sha256",
            "billed_resource_ids", "posted_bills_credits",
            "first_gate_posted_bill_credits")
    if not all(first.get(key) == second.get(key) for key in keys):
        return False
    try:
        at_first = datetime.fromisoformat(first["at"])
        at_second = datetime.fromisoformat(second["at"])
        current = now or datetime.now(timezone.utc)
        if (at_first.tzinfo is None or at_second.tzinfo is None or
                (at_second - at_first).total_seconds() <
                PILOT_RECONCILIATION_MIN_SECONDS or
                not -120 <= (current - at_second).total_seconds() <= 900):
            return False
        gate = json.loads(GATE_STATE.read_text())
        report = gate.get("reports", {}).get("confirm", {})
        if (first["first_gate_confirm_eval_id"] !=
                gate.get("evals", {}).get("confirm", {}).get("eval_id") or
                first["first_gate_report_sha256"] != report.get("sha256") or
                first["pilot_training_run_id"] != PILOT_ID or
                amount(first["pilot_training_posted_bill_credits"]) <= 0 or
                amount(by_run.get(PILOT_ID, 0)) !=
                amount(first["pilot_training_posted_bill_credits"]) or
                any(row.get("first_gate_bill_already_net_of_fresh_wallet")
                    is not True or
                    row.get("first_gate_unposted_tail_reserve_credits") !=
                    str(PILOT_UNPOSTED_RESERVE) for row in rows)):
            return False
        ids = first["billed_resource_ids"]
        bills = first["posted_bills_credits"]
        expected_ids = {
            "dev": gate.get("evals", {}).get("dev", {}).get("eval_id"),
            "confirm": gate.get("evals", {}).get("confirm", {}).get("eval_id"),
        }
        expected_ids.update({
            f"diagnostic-{case}": record.get("diagnostic_id")
            for case, record in gate.get("diagnostics", {}).items()})
        if (not isinstance(ids, dict) or not isinstance(bills, dict) or
                ids != expected_ids or set(ids) != set(bills) or
                not all(ids.values())):
            return False
        current_bills = {name: amount(by_run.get(resource_id, 0))
                         for name, resource_id in ids.items()}
        if (current_bills["dev"] <= 0 or current_bills["confirm"] <= 0 or
                any(current_bills[name] != amount(bills[name]) for name in ids) or
                sum(current_bills.values(), Decimal(0)) !=
                amount(first["first_gate_posted_bill_credits"])):
            return False
    except (KeyError, TypeError, ValueError, RuntimeError):
        return False
    return True


def protected_holds(by_run: dict, pricing_quote: dict) -> dict:
    v14 = gate_remaining_hold(GATE_STATE, V14_STAGE_CAPS, by_run)
    v16 = gate_remaining_hold(V4_GATE_STATE, V16_STAGE_CAPS, by_run)
    v14_stable = stable_v14_bill_tail(by_run)
    v14_remaining = (PILOT_UNPOSTED_RESERVE if v14_stable else
                     amount(v14["remaining_credits"]))
    non_eval_remaining = (OTHER_HOLDS - V16_HOLDS["v4_pilot"] +
                          PILOT_TRAINING_TAIL_RESERVE
                          if v14_stable else OTHER_HOLDS)
    v16_remaining = amount(v16["remaining_credits"])
    direct_posted = (amount(pricing_quote["posted_full_evaluations_credits"]) +
                     amount(pricing_quote["posted_diagnostics_credits"]))
    require(direct_posted <= DIRECT_HOLD,
            "External match posted bills exceeded its 31-credit hold")
    direct_remaining = DIRECT_HOLD - direct_posted
    total = (non_eval_remaining + V5_SCREEN_ALLOWANCE +
             SEEDED_V5_MINI_SCREEN_HOLD + v14_remaining +
             v16_remaining + LIVE_PROTOCOL_GATE_HOLD + direct_remaining)
    return {"non_evaluation_holds_credits": str(non_eval_remaining),
            "protected_150_credit_margin_included": True,
            "pilot_training_hold_released": v14_stable,
            "pilot_training_tail_reserve_credits":
                str(PILOT_TRAINING_TAIL_RESERVE if v14_stable else
                    V16_HOLDS["v4_pilot"]),
            "v5_screen_allowance_credits": str(V5_SCREEN_ALLOWANCE),
            "seeded_v5_mini_screen_hold_credits":
                str(SEEDED_V5_MINI_SCREEN_HOLD),
            "v14_gate_remaining_credits": str(v14_remaining),
            "v14_stable_bill_tail_released": v14_stable,
            "v14_stage_bills": v14,
            "v16_gate_remaining_credits": str(v16_remaining),
            "v16_stage_bills": v16,
            "exact_live_protocol_game_gate_hold_credits":
                str(LIVE_PROTOCOL_GATE_HOLD),
            "external_match_remaining_credits": str(direct_remaining),
            "total_forward_holds_credits": str(total),
            "posted_ledger_subtracted_from_wallet_again": False}


def require_reconciled_wallet(wallet: Decimal, wallet_checked_at: str,
                              holds: dict) -> Decimal:
    """Check that a fresh quote includes bills used to release old holds."""
    if holds["pilot_training_hold_released"]:
        rows = json.loads(V4_GATE_STATE.read_text())["pilot_bill_observations"]
        quote_at = datetime.fromisoformat(wallet_checked_at.replace("Z", "+00:00"))
        observed_at = datetime.fromisoformat(rows[-1]["at"])
        require(quote_at >= observed_at,
                "Fresh wallet quote predates stable pilot and gate bill observation")
        posted_reconciled = (
            amount(rows[-1]["pilot_training_posted_bill_credits"]) +
            amount(rows[-1]["first_gate_posted_bill_credits"]))
        require(wallet <= WALLET_ANCHOR - posted_reconciled + Decimal("0.01"),
                "Fresh wallet has not reflected reconciled pilot and game-gate bills")
    return wallet


def pricing(client, saved: dict, by_run: dict) -> dict:
    units = {}
    for model, run_id in HISTORICAL_MINIMAL_RUNS.items():
        bill = amount(by_run.get(run_id, 0))
        require(bill > 0, f"Historical {model} direct-game bill is not posted")
        units[model] = max(HISTORICAL_MINIMAL_100[model], bill) / 100
    diag_total = Decimal(0)
    for arm in ("step49", "candidate"):
        for model in MODELS:
            for seat in (0, 1):
                record = saved.get("diagnostics", {}).get(arm, {}).get(model, {}).get(
                    str(seat), {})
                if record.get("eval_run_id"):
                    bill = amount(by_run.get(record["eval_run_id"], 0))
                    if bill > 0:
                        diag_total += bill
                        units[model] = max(units[model], bill)
    projected_eval = Decimal(0)
    posted_eval = Decimal(0)
    for arm in ("step49", "candidate"):
        for model in MODELS:
            baseline = PRICE_MULTIPLIER * Decimal(GAME_COUNT) * units[model]
            run_id = saved.get("evals", {}).get(arm, {}).get(model)
            bill = amount(by_run.get(run_id, 0)) if run_id else Decimal(0)
            posted_eval += bill
            projected_eval += max(baseline, bill)
    require(projected_eval <= EVAL_CAP and diag_total <= DIAGNOSTIC_CAP,
            "External-model projected games or diagnostics exceed 31-credit allocation")
    return {"model_per_game_reference_credits":
                {key: str(value) for key, value in units.items()},
            "projected_four_evaluations_credits": str(projected_eval),
            "posted_full_evaluations_credits": str(posted_eval),
            "posted_diagnostics_credits": str(diag_total),
            "evaluation_cap_credits": str(EVAL_CAP),
            "diagnostic_cap_credits": str(DIAGNOSTIC_CAP),
            "direct_hold_credits": str(DIRECT_HOLD),
            "provider_dollar_autostop": False}


def preflight(client, saved: dict, candidate: dict, wallet_balance: object,
              wallet_checked_at: str | None) -> dict:
    require(candidate["candidate_kind"] != "v5",
            "V5 paid external comparison needs its own physically replayed "
            "same-candidate full-game promotion receipt")
    pin_state(saved, candidate)
    candidate_step = verify_candidate(client, candidate)
    available = {row.base_model_slug: row for row in
                 client.evals.list_options().models}
    require(all(slug in available and "minimal" in
                available[slug].options["reasoning_effort"].choices
                for slug in MODELS.values()),
            "GPT and Claude must both support pinned minimal reasoning")
    _total, by_run = posted_costs(client)
    gate_id = require_completed_v14(client, by_run)
    v4_gate_id = (require_completed_v4_game_gate(
        client, by_run, candidate["candidate_checkpoint_id"], candidate_step)
        if candidate["candidate_kind"] == "v4" else None)
    require(amount(by_run.get(PILOT_ID, 0)) > 0,
            "Terminal pilot bill has not posted")
    cost = pricing(client, saved, by_run)
    holds = protected_holds(by_run, cost)
    wallet = fresh_wallet(wallet_balance, wallet_checked_at)
    require_reconciled_wallet(wallet, wallet_checked_at, holds)
    require(wallet >= amount(holds["total_forward_holds_credits"]),
            "Fresh wallet does not cover the 150-credit margin, unsettled "
            "game-gate capacity, v5 screen, and external match")
    return {"v14_confirm_eval_id": gate_id,
            "v4_same_candidate_confirm_eval_id": v4_gate_id,
            "pricing": cost, "protected_holds": holds,
            "wallet_balance_credits": str(wallet),
            "wallet_checked_at": wallet_checked_at,
            "other_protected_holds_credits":
                holds["non_evaluation_holds_credits"],
            "direct_match_hold_credits": str(DIRECT_HOLD),
            "uncommitted_after_holds_credits":
                str(wallet - amount(holds["total_forward_holds_credits"])),
            "posted_ledger_subtracted_again": False}


def verify_diagnostic(client, record: dict, identity: tuple,
                      model: str, deployment_id: str,
                      checkpoint_id: str) -> str:
    diag_id = record.get("id")
    require(diag_id and client.diagnostics.get_status(diag_id).status == "completed",
            "External diagnostic is incomplete")
    report = client.diagnostics.get_diagnostics(diag_id)
    require(report.benchmark_diagnostic_id == diag_id and
            report.base_model_slug == MODELS[model] and
            report.status == "completed" and not report.failure and
            len(report.tasks or []) == 1 and report.eval_run_id,
            "External diagnostic changed model or failed")
    item = report.tasks[0]
    require(item.status == "completed" and
            item.termination_reason == "ENV_DONE" and item.trajectory_id,
            "External diagnostic lacks a native game")
    audit_case(client, item, identity, deployment_id, checkpoint_id)
    require(record.get("eval_run_id", report.eval_run_id) == report.eval_run_id,
            "External diagnostic billing run changed")
    record["eval_run_id"] = report.eval_run_id
    return report.eval_run_id


def verify_arm_diagnostics(client, saved: dict, arm: str) -> None:
    target = (saved["step49_deployment_id"], saved["step49_checkpoint_id"])
    if arm == "candidate":
        target = (saved["candidate_deployment_id"],
                  saved["candidate_checkpoint_id"])
    for model in MODELS:
        for seat, identity in DIAGNOSTIC_CASES.items():
            record = saved.get("diagnostics", {}).get(arm, {}).get(model, {}).get(
                str(seat), {})
            verify_diagnostic(client, record, identity, model, *target)


def verify_existing_eval(client, saved: dict, arm: str, model: str) -> None:
    run_id = saved.get("evals", {}).get(arm, {}).get(model)
    record = saved.get("specs", {}).get(arm, {})
    require(run_id and record.get("bench_id"), "No pinned external evaluation")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    require(run.agent_id == PROJECT_ID and run.bench_id == record["bench_id"] and
            run.base_model_slug == MODELS[model] and
            run.parent_checkpoint_id is None and run.training_run_id is None and
            run.deployment_id is None and run.total_rollouts == GAME_COUNT and
            selection is not None and selection.split == "test" and
            selection.selected_task_count == GAME_COUNT and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in OPTIONS.items()),
            "Existing external evaluation differs from the pinned request")


def _write_report(value: dict) -> str:
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    temporary = REPORT.with_name(REPORT.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, REPORT)
    return _sha(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "preflight",
                                            "diagnose", "upload", "eval", "report"))
    parser.add_argument("--candidate-kind", choices=("pilot", "v4", "v5"),
                        default="pilot")
    parser.add_argument("--candidate-checkpoint-id")
    parser.add_argument("--candidate-deployment-id")
    parser.add_argument("--candidate-training-run-id")
    parser.add_argument("--arm", choices=("step49", "candidate"))
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--seat", type=int, choices=(0, 1))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at")
    args = parser.parse_args()
    candidate = candidate_identity(args.candidate_kind,
                                   args.candidate_checkpoint_id,
                                   args.candidate_deployment_id,
                                   args.candidate_training_run_id)
    if args.command == "plan":
        print(json.dumps(plan(candidate), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read_state(), indent=2))
        return
    client = checked_client()
    links = PlatformLinks(ORG)
    if args.command == "report":
        with locked_state():
            saved = read_state()
            pin_state(saved, candidate)
            verify_candidate(client, candidate)
            reports = {}
            for arm in ("step49", "candidate"):
                record = saved.get("specs", {}).get(arm, {})
                deployment_id = (STEP49_DEPLOYMENT_ID if arm == "step49" else
                                 candidate["candidate_deployment_id"])
                checkpoint_id = (SOURCE_CHECKPOINT_ID if arm == "step49" else
                                 candidate["candidate_checkpoint_id"])
                require(record.get("bench_id") and
                        record.get("cloud_runtime_content_hash"),
                        "Both exact external specs are required")
                reports[arm] = {}
                for model in MODELS:
                    eval_id = saved.get("evals", {}).get(arm, {}).get(model)
                    require(eval_id, "All four external evaluations are required")
                    reports[arm][model] = read_run(
                        client, record["bench_id"], eval_id,
                        arm=arm, model=model, deployment_id=deployment_id,
                        checkpoint_id=checkpoint_id,
                        expected_runtime_hash=record["cloud_runtime_content_hash"])
            require(len({reports[arm][model]["runtime_content_hash"]
                         for arm in reports for model in MODELS}) == 1,
                    "External comparison arms used different physical runtimes")
            comparisons = {model: compare_arms(reports["step49"][model],
                                                reports["candidate"][model])
                           for model in MODELS}
            value = {"version": "hybrid-external-match-v15-native-v1",
                     "runtime_sha256": saved["runtime_sha256"],
                     "openings_sha256": OPENINGS_SHA256,
                     "candidate": candidate, "reports": reports,
                     "comparisons": comparisons}
            digest = _write_report(value)
            saved["report_sha256"] = digest
            write_state(saved)
        print(json.dumps({"report": str(REPORT), "sha256": digest,
                          "comparisons": comparisons}, indent=2))
        return
    require(args.wallet_balance is not None and args.wallet_checked_at,
            "A fresh wallet balance and timestamp are required")
    with locked_state():
        saved = read_state()
        evidence = preflight(client, saved, candidate,
                             args.wallet_balance, args.wallet_checked_at)
        if args.command == "preflight":
            print(json.dumps(evidence | {"no_cloud_resource_created": True},
                             indent=2))
            return
        require(args.arm in ("step49", "candidate"), "Select one comparison arm")
        arm = args.arm
        deployment_id = (STEP49_DEPLOYMENT_ID if arm == "step49" else
                         candidate["candidate_deployment_id"])
        checkpoint_id = (SOURCE_CHECKPOINT_ID if arm == "step49" else
                         candidate["candidate_checkpoint_id"])
        identity = {"arm": arm, "deployment_id": deployment_id,
                    "checkpoint_id": checkpoint_id,
                    "runtime_sha256": saved["runtime_sha256"]}
        if args.command == "diagnose":
            require(args.model in MODELS and args.seat in (0, 1),
                    "Choose one model and seat for the diagnostic")
            model, seat = args.model, args.seat
            record = saved.setdefault("diagnostics", {}).setdefault(arm, {}).setdefault(
                model, {}).setdefault(str(seat), {})
            if not record.get("id"):
                require(not record.get("submitted"),
                        "Diagnostic receipt may be lost; inspect Trajectory before retry")
                record["submitted"] = True
                write_state(saved)
                kind, seed, _ = DIAGNOSTIC_CASES[seat]
                with tempfile.TemporaryDirectory(prefix="pool-v15-diagnostic-") as folder:
                    root = stage_runtime(folder)
                    require(runtime_digest(root) == EXPECTED_RUNTIME,
                            "Diagnostic physical runtime changed")
                    target = task_spec(arm, kind, seed, seat,
                                       deployment_id, checkpoint_id,
                                       with_runtime=True)
                    receipt = start_task_diagnostic(
                        client, target, agent_id=PROJECT_ID, root=root,
                        base_model_slug=MODELS[model],
                        options={key: value for key, value in OPTIONS.items()
                                 if not key.startswith("val_")})
                record["id"] = receipt.benchmark_diagnostic_id
                write_state(saved)
            else:
                verify_diagnostic(client, record, DIAGNOSTIC_CASES[seat], model,
                                  deployment_id, checkpoint_id)
                write_state(saved)
            print(json.dumps({"diagnostic_id": record["id"],
                              "pricing": evidence["pricing"]}, indent=2))
            return
        verify_arm_diagnostics(client, saved, arm)
        _, by_run = posted_costs(client)
        cost = pricing(client, saved, by_run)
        require(all(amount(by_run.get(saved["diagnostics"][arm][model][str(seat)]
                                       ["eval_run_id"], 0)) > 0
                    for model in MODELS for seat in (0, 1)),
                "Arm diagnostics must be billed before upload or evaluation")
        record = saved.setdefault("specs", {}).setdefault(arm, {})
        if args.command == "upload":
            if not record.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix="pool-v15-upload-") as folder:
                    root = stage_runtime(folder)
                    require(runtime_digest(root) == EXPECTED_RUNTIME,
                            "External upload runtime changed")
                    if record.get("upload_operation_id"):
                        operation = get_operation(client, record["upload_operation_id"])
                    else:
                        fresh_wallet(args.wallet_balance, args.wallet_checked_at)
                        operation = start_push(
                            client, build_spec(arm, deployment_id, checkpoint_id),
                            agent_id=PROJECT_ID, root=root, build_images=True,
                            idempotency_key=key("upload", identity))
                        record["upload_operation_id"] = operation.id
                        write_state(saved)
                    result = operation.result(timeout=45 * 60)
                    record["bench_id"] = result.status.bench_id
                    write_state(saved)
            _mapping, cloud_hash = task_map(client, record["bench_id"], arm,
                                            deployment_id, checkpoint_id)
            if record.get("cloud_runtime_content_hash"):
                require(record["cloud_runtime_content_hash"] == cloud_hash,
                        "Uploaded external runtime changed")
            record["cloud_runtime_content_hash"] = cloud_hash
            write_state(saved)
            print(json.dumps({"bench_id": record["bench_id"],
                              "url": links.spec(PROJECT_ID, record["bench_id"]),
                              "pricing": cost}, indent=2))
            return
        require(args.command == "eval" and args.model in MODELS,
                "Choose a model for one full evaluation")
        for other in ("step49", "candidate"):
            verify_arm_diagnostics(client, saved, other)
            other_record = saved.get("specs", {}).get(other, {})
            target_deployment = (STEP49_DEPLOYMENT_ID if other == "step49" else
                                 candidate["candidate_deployment_id"])
            target_checkpoint = (SOURCE_CHECKPOINT_ID if other == "step49" else
                                 candidate["candidate_checkpoint_id"])
            require(other_record.get("bench_id") and
                    other_record.get("cloud_runtime_content_hash"),
                    "Upload both comparison arms before full evaluations")
            _mapping, cloud_hash = task_map(
                client, other_record["bench_id"], other,
                target_deployment, target_checkpoint)
            require(cloud_hash == other_record["cloud_runtime_content_hash"],
                    "Comparison arm runtime changed")
        require(saved["specs"]["step49"]["cloud_runtime_content_hash"] ==
                saved["specs"]["candidate"]["cloud_runtime_content_hash"],
                "Both arms must use the same cloud physical runtime")
        model = args.model
        prior_id = saved.setdefault("evals", {}).setdefault(arm, {}).get(model)
        if prior_id:
            verify_existing_eval(client, saved, arm, model)
            existing = True
        else:
            fresh_wallet(args.wallet_balance, args.wallet_checked_at)
            receipt = client.evals.create(
                bench_id=record["bench_id"], base_model_slug=MODELS[model],
                task_split="test", options=OPTIONS,
                display_name=f"V15 {model} vs Qwen {arm} v14-prompt 24 games",
                idempotency_key=key(f"eval/{record['bench_id']}/{model}", identity))
            prior_id = receipt.eval_run_id
            saved["evals"][arm][model] = prior_id
            write_state(saved)
            existing = False
        print(json.dumps({"eval_id": prior_id, "existing": existing,
                          "url": links.evaluation(prior_id),
                          "pricing": cost}, indent=2))


if __name__ == "__main__":
    main()
