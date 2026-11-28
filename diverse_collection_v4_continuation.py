"""Guarded, finite 20-step v4 continuation from the successful GSPO10 pilot.

``plan`` is offline. ``preflight``, ``recover``, and ``watchdog`` are read-only
unless watchdog is explicitly given ``--cancel-on-limit``. Only ``submit``
creates paid cloud work. The benchmark is the exact v4 full-control physics
spec already screened with the v14 playable prompt; no game-gate result is
assumed. Independent full games must decide whether to promote its weights.

This is a finite optimizer run, not a provider-enforced dollar/rollout limit.
Use an always-on watchdog if the local laptop will be closed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import MODEL, ORG, SOURCE_CHECKPOINT_ID, checked_client, posted_costs
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from diverse_collection_v4_pilot import (
    PILOT_CAP, PILOT_STEPS, TRAIN_OPTIONS as PILOT_OPTIONS,
    checked_pilot_state, verify_existing_run as verify_pilot_run,
    verify_native_report,
)
from diverse_collection_v4_screen import (
    REPORT, SAMPLE_ROLLOUTS, TEST_STATES, audit_all_diagnostics, checked_project,
    checked_state, diagnostic_pricing, request_key,
)
from diverse_collection_v3_pilot import PROJECT_ID


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v4-continuation-state.json"
OTHER_LONG_STATE = ROOT / ".trajectory-diverse-v5-long-state.json"
PILOT_ID = "trn_b07b1d247325418f84588877df4d80e2"
PILOT_STEP10_CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
STEPS = 20
BATCH = 2
GROUP = 8
NOMINAL_TRAIN_ROLLOUTS = STEPS * BATCH * GROUP
# Twelve times nominal allows roughly seven times the pilot's observed
# 267/160 retry ratio. This is a watchdog threshold, not a provider stop.
TRAIN_ATTEMPT_ALLOWANCE = 12 * NOMINAL_TRAIN_ROLLOUTS
VALIDATION_ATTEMPT_ALLOWANCE = 2 * 3 * TEST_STATES  # step 0, 10, 20
PRICE_MULTIPLIER = Decimal("3")
OPTIMIZER_ALLOWANCE = Decimal("10")
LONG_HOLD = Decimal("100")
STAGE_CAP = Decimal("50")
# From CREDIT_BUDGET_2026_11_27.md: 509.3128 already contains this 100-credit
# longer-training hold. Add only the separate two-credit v5 screen allowance.
WALLET_HOLDS = Decimal("511.3128")
PILOT_OBSERVED_ATTEMPTS = 267
WALLET_ANCHOR = Decimal("542.04")
WALLET_ANCHOR_AT = "2026-11-27T00:56:55Z"
POSTED_LEDGER_BASELINE = Decimal("490.728668")
SNAPSHOT_DRIFT_ALLOWANCE = Decimal("15")
SNAPSHOT_MAX_AGE_SECONDS = 7200

# A fresh optimizer/LR schedule is necessary: full resume would restore the
# completed ten-step pilot schedule. The parent weights have ten real updates.
TRAIN_OPTIONS = {
    **PILOT_OPTIONS,
    "num_steps": STEPS,
    "lr_warmup_steps": 2,
    "lr_hold_steps": STEPS,
    "val_interval_steps": 10,
    "val_num_tasks": TEST_STATES,
    "val_trajectories_per_task": 1,
    "load_weights_only": True,
}


def options_sha256() -> str:
    return hashlib.sha256(json.dumps(TRAIN_OPTIONS, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def display_name(screen: dict) -> str:
    return f"V4 post-break GSPO20 pilot-step10 {screen['eval_id'][-8:]}"


def identity(screen: dict) -> dict:
    return {"organization": ORG, "project_id": PROJECT_ID,
            "model": MODEL, "spec_name": screen["spec_name"],
            "bench_id": screen["bench_id"], "screen_eval_id": screen["eval_id"],
            "runtime_sha256": screen["runtime_sha256"],
            "screen_report_sha256": screen["sample_report_sha256"],
            "pilot_id": PILOT_ID,
            "pilot_checkpoint_id": PILOT_STEP10_CHECKPOINT_ID,
            "train_options_sha256": options_sha256()}


def read_state(screen: dict) -> dict:
    expected = identity(screen)
    saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(isinstance(saved, dict), "Continuation state must be an object")
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved continuation has another {key}")
    return expected | saved


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def verify_pilot(client, screen: dict) -> dict:
    """Require the exact optimizer-updated step-10 pilot, not its step zero."""
    saved = checked_pilot_state(screen)
    require(saved.get("pilot_id") == PILOT_ID and
            saved.get("pilot_request_options_sha256") ==
            saved.get("train_options_sha256") and
            saved.get("checkpoint_id") == SOURCE_CHECKPOINT_ID,
            "Pinned pilot receipt is missing or has a different source")
    run = client.rl.runs.retrieve(PILOT_ID)
    verify_pilot_run(run, screen)
    progress = client.rl.runs.progress(PILOT_ID)
    require(run.training_run_id == PILOT_ID and run.status == "succeeded" and
            progress.completed_steps == PILOT_STEPS and
            progress.total_steps == PILOT_STEPS,
            "Pilot must have succeeded with exactly ten optimizer steps")
    metrics = list(client.rl.runs.list_step_metrics(PILOT_ID))
    require(sorted(row.step for row in metrics) == list(range(1, PILOT_STEPS + 1)),
            "Pilot lacks ten posted optimizer metrics")
    heldout = list(client.rl.rewards.list_held_out_rewards(PILOT_ID))
    require(sorted(row.step for row in heldout) == [0, 5, 10] and
            all(row.round_completed is True and
                row.expected_samples == TEST_STATES and
                row.completed_samples == TEST_STATES and
                row.failed_samples == 0 and row.cancelled_samples == 0
                for row in heldout),
            "Pilot held-out validation is incomplete")
    matches = [item for item in client.rl.checkpoints.list(PILOT_ID)
               if item.step_index == PILOT_STEPS and item.is_deployable]
    require(len(matches) == 1 and
            matches[0].checkpoint_id == PILOT_STEP10_CHECKPOINT_ID and
            matches[0].training_run_id == PILOT_ID and
            matches[0].base_model_slug == MODEL,
            "Pilot step-ten checkpoint lineage changed")
    exact = client.rl.checkpoints.retrieve(PILOT_ID, step_index=PILOT_STEPS)
    require(exact.checkpoint_id == PILOT_STEP10_CHECKPOINT_ID and
            exact.training_run_id == PILOT_ID and exact.is_deployable,
            "Exact step-ten checkpoint does not resolve to the pinned weights")
    attempts = list(client.trajectories.list(training_run_id=PILOT_ID, limit=100))
    require(len(attempts) == PILOT_OBSERVED_ATTEMPTS and
            all(item.status == "completed" for item in attempts),
            "Pilot's 267 native training trajectories are incomplete")
    return {"pilot_id": PILOT_ID, "pilot_checkpoint_id": exact.checkpoint_id,
            "pilot_optimizer_steps": PILOT_STEPS,
            "pilot_training_trajectories": len(attempts),
            "pilot_heldout_rounds": [0, 5, 10]}


def projection(screen_unit: Decimal, pilot_bill: Decimal,
               pilot_attempts: int) -> dict:
    require(pilot_bill > 0 and pilot_bill <= PILOT_CAP and pilot_attempts > 0,
            "Positive posted pilot bill inside its 70-credit hold is required")
    unit = max(screen_unit, pilot_bill / pilot_attempts)
    estimate = (PRICE_MULTIPLIER * unit *
                (TRAIN_ATTEMPT_ALLOWANCE + VALIDATION_ATTEMPT_ALLOWANCE) +
                OPTIMIZER_ALLOWANCE)
    return {"screen_unit_credits": str(screen_unit),
            "pilot_bill_credits": str(pilot_bill),
            "pilot_per_trajectory_credits": str(pilot_bill / pilot_attempts),
            "planning_unit_credits": str(unit),
            "price_multiplier": str(PRICE_MULTIPLIER),
            "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "train_attempt_allowance": TRAIN_ATTEMPT_ALLOWANCE,
            "validation_attempt_allowance": VALIDATION_ATTEMPT_ALLOWANCE,
            "optimizer_allowance_credits": str(OPTIMIZER_ALLOWANCE),
            "projected_training_credits": str(estimate),
            "existing_long_training_hold_credits": str(LONG_HOLD),
            "experimental_stage_cap_credits": str(STAGE_CAP),
            "passes": estimate <= STAGE_CAP,
            "provider_dollar_or_rollout_autostop": False}


def verify_continuation_run(run, screen: dict) -> None:
    require(run.agent_id == PROJECT_ID and
            run.bench_id == screen["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == PILOT_STEP10_CHECKPOINT_ID and
            run.display_name == display_name(screen) and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in TRAIN_OPTIONS.items()),
            "Existing continuation differs from the pinned 20-step request")


def find_existing_run(client, screen: dict):
    matches = [run for run in client.rl.runs.list(screen["bench_id"], limit=100)
               if run.display_name == display_name(screen)]
    require(len(matches) <= 1,
            "Multiple same-name continuation runs exist; inspect before retrying")
    if matches:
        verify_continuation_run(matches[0], screen)
        return matches[0]
    return None


def checked_wallet(balance: object, checked_at: str | None,
                   *, now: datetime | None = None) -> tuple[Decimal, str]:
    """Use a fresh wallet, or the exact user quote while all holds remain covered."""
    try:
        return fresh_wallet(balance, checked_at, now=now), "fresh"
    except RuntimeError:
        require(checked_at == WALLET_ANCHOR_AT and
                amount(balance) == WALLET_ANCHOR,
                "A fresh wallet quote or the exact protected user snapshot is required")
        checked = datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
        age = ((now or datetime.now(timezone.utc)) - checked).total_seconds()
        require(-120 <= age <= SNAPSHOT_MAX_AGE_SECONDS,
                "Protected wallet snapshot is older than two hours")
        require(WALLET_ANCHOR >= WALLET_HOLDS + SNAPSHOT_DRIFT_ALLOWANCE,
                "Wallet snapshot lacks held credits and drift allowance")
        return WALLET_ANCHOR, "bounded_user_snapshot"


def preflight(client, screen: dict, wallet_balance: object,
              wallet_checked_at: str | None) -> dict:
    if OTHER_LONG_STATE.is_file():
        other = json.loads(OTHER_LONG_STATE.read_text())
        require(not other.get("training_run_id"),
                "A v5 long run already claims the same 100-credit training hold")
    wallet, wallet_mode = checked_wallet(wallet_balance, wallet_checked_at)
    require(wallet >= WALLET_HOLDS,
            f"Wallet {wallet} does not cover {WALLET_HOLDS} held credits")
    report = verify_native_report(client, screen, REPORT)
    require(report["summary"]["passes"] is True,
            "Exact v4 native screen did not pass")
    pilot = verify_pilot(client, screen)
    diagnostics = audit_all_diagnostics(client, screen)
    ledger_total, by_run = posted_costs(client)
    if wallet_mode != "fresh":
        require(amount(ledger_total) <=
                POSTED_LEDGER_BASELINE + SNAPSHOT_DRIFT_ALLOWANCE,
                "Posted ledger has grown beyond the snapshot drift allowance")
    pricing = diagnostic_pricing(diagnostics["rows"], by_run)
    require(pricing["passes_sample_cap"] is True and
            screen["eval_id"] in by_run,
            "V4 screen diagnostic/sample bills have not posted")
    sample_bill = amount(by_run[screen["eval_id"]])
    require(sample_bill > 0 and sample_bill <= Decimal("2"),
            "V4 native screen bill is missing or exceeds its allowance")
    require(PILOT_ID in by_run,
            "Ten-step pilot bill must be posted before continuation")
    screen_unit = max(sample_bill / SAMPLE_ROLLOUTS,
                      amount(pricing["largest_diagnostic_bill_credits"]))
    costs = projection(screen_unit, amount(by_run[PILOT_ID]),
                       pilot["pilot_training_trajectories"])
    require(costs["passes"],
            f"Continuation projects above the 50-credit experimental stage cap: {costs}")
    checked_wallet(wallet_balance, wallet_checked_at)  # replay may age quote
    return {**identity(screen), **pilot, "cost_projection": costs,
            "wallet_balance_credits": str(wallet),
            "wallet_checked_at": wallet_checked_at,
            "wallet_mode": wallet_mode,
            "bounded_snapshot_drift_allowance_credits":
                str(SNAPSHOT_DRIFT_ALLOWANCE if wallet_mode != "fresh" else 0),
            "wallet_holds_credits": str(WALLET_HOLDS),
            "posted_ledger_subtracted_again": False,
            "independent_full_game_promotion_required": True,
            "requires_200_game_gate_before_experimental_training": False}


def watchdog_snapshot(client, screen: dict, run_id: str) -> dict:
    run = client.rl.runs.retrieve(run_id)
    verify_continuation_run(run, screen)
    progress = client.rl.runs.progress(run_id)
    # The SDK returns one page by default. Count every page so the attempt
    # guard can actually detect a run that grows beyond the planning limit.
    attempt_statuses: Counter[str] = Counter()
    attempt_count = 0
    for page in client.trajectories.list(training_run_id=run_id, limit=100).iter_pages():
        attempt_count += len(page.items)
        attempt_statuses.update(item.status for item in page.items)
    _, by_run = posted_costs(client)
    bill = amount(by_run.get(run_id, 0))
    breached = attempt_count > TRAIN_ATTEMPT_ALLOWANCE or bill > STAGE_CAP
    return {"training_run_id": run_id, "status": run.status,
            "completed_steps": progress.completed_steps,
            "total_steps": progress.total_steps,
            "attempted_training_rollouts": attempt_count,
            "trajectory_statuses": dict(attempt_statuses),
            "posted_bill_credits": str(bill), "posted_bill_may_lag": True,
            "train_attempt_allowance": TRAIN_ATTEMPT_ALLOWANCE,
            "existing_long_training_hold_credits": str(LONG_HOLD),
            "experimental_stage_cap_credits": str(STAGE_CAP),
            "breached": breached,
            "provider_dollar_or_rollout_autostop": False}


def plan() -> dict:
    return {"organization": ORG, "model": MODEL, "pilot_id": PILOT_ID,
            "pilot_step10_checkpoint_id": PILOT_STEP10_CHECKPOINT_ID,
            "steps": STEPS, "train_options": TRAIN_OPTIONS,
            "train_options_sha256": options_sha256(),
            "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "train_attempt_allowance": TRAIN_ATTEMPT_ALLOWANCE,
            "validation_attempt_allowance": VALIDATION_ATTEMPT_ALLOWANCE,
            "existing_long_training_hold_credits": str(LONG_HOLD),
            "experimental_stage_cap_credits": str(STAGE_CAP),
            "wallet_holds_credits": str(WALLET_HOLDS),
            "requires_pilot_ten_step_lineage": True,
            "requires_pilot_posted_bill": True,
            "requires_fresh_or_protected_user_wallet": True,
            "requires_200_game_gate_before_experimental_training": False,
            "independent_full_game_promotion_required": True,
            "provider_dollar_or_rollout_autostop": False,
            "no_cloud_resource_created": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "submit",
                                            "recover", "watchdog"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="Provider UI wallet timestamp, ISO8601 UTC; exact protected user snapshot accepted for two hours")
    parser.add_argument("--cancel-on-limit", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    screen = checked_state()
    if args.command in {"preflight", "submit"}:
        require(args.wallet_balance is not None and args.wallet_checked_at is not None,
                "A provider UI wallet quote is required")
        checked_wallet(args.wallet_balance, args.wallet_checked_at)
    client = checked_client()
    checked_project(client)
    links = PlatformLinks(ORG)
    if args.command == "watchdog":
        saved = read_state(screen)
        run_id = saved.get("training_run_id")
        require(run_id, "No continuation training run recorded")
        snapshot = watchdog_snapshot(client, screen, run_id)
        if (snapshot["breached"] and args.cancel_on_limit and
                snapshot["status"] not in {"succeeded", "failed", "cancelled"}):
            client.rl.runs.cancel(run_id)
            snapshot["cancellation_requested"] = True
        else:
            snapshot["cancellation_requested"] = False
        print(json.dumps({**snapshot, "url": links.training(run_id)}, indent=2))
        return
    if args.command == "recover":
        with locked_state():
            saved = read_state(screen)
            if saved.get("training_run_id"):
                run = client.rl.runs.retrieve(saved["training_run_id"])
                verify_continuation_run(run, screen)
            else:
                run = find_existing_run(client, screen)
                require(run is not None, "No matching continuation run exists")
                saved["training_run_id"] = run.training_run_id
                write_state(saved)
        print(json.dumps({"training_run_id": run.training_run_id,
                          "status": run.status, "url": links.training(run.training_run_id),
                          "no_cloud_resource_created": True}, indent=2))
        return
    evidence = preflight(client, screen, args.wallet_balance, args.wallet_checked_at)
    if args.command == "preflight":
        print(json.dumps({**evidence, "no_cloud_resource_created": True}, indent=2))
        return
    with locked_state():
        saved = read_state(screen)
        if saved.get("training_run_id"):
            run = client.rl.runs.retrieve(saved["training_run_id"])
            verify_continuation_run(run, screen)
            existing = True
        else:
            run = find_existing_run(client, screen)
            if run is None:
                # The key is stable across SDK timeouts; search first, then
                # replaying this request cannot create a second run.
                key = request_key(
                    f"v4-continuation20/{PILOT_ID}/{PILOT_STEP10_CHECKPOINT_ID}/"
                    f"{screen['bench_id']}/{screen['eval_id']}/{options_sha256()}",
                    screen["runtime_sha256"])
                checked_wallet(args.wallet_balance, args.wallet_checked_at)
                receipt = client.rl.train(
                    bench_id=screen["bench_id"], base_model_slug=MODEL,
                    parent_checkpoint_id=PILOT_STEP10_CHECKPOINT_ID,
                    options=TRAIN_OPTIONS, display_name=display_name(screen),
                    idempotency_key=key)
                run_id = receipt.training_run_id
                existing = False
            else:
                run_id = run.training_run_id
                existing = True
            saved.update(training_run_id=run_id,
                         wallet_at_submit=str(amount(args.wallet_balance)),
                         cost_projection=evidence["cost_projection"])
            write_state(saved)
        run_id = saved["training_run_id"]
    print(json.dumps({"training_run_id": run_id, "existing": existing,
                      "url": links.training(run_id), **evidence,
                      "watchdog_required_from_always_on_host": True}, indent=2))


if __name__ == "__main__":
    main()
