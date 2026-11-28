"""Guarded post-break GSPO pilot launcher; no cloud work on import.

The paid ``submit-pilot`` command is disabled until the complete v4 native
sample screen passes, its physical replay is repeated, its bill posts, and a
fresh provider wallet covers every existing hold plus the pilot reserve.
The ten-step run is finite, but Trajectory does not enforce a dollar or total
rollout cap. ``watchdog --cancel-on-limit`` must be run by a live monitor.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              checked_client, posted_costs)
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from diverse_collection_v4_screen import (EVAL_OPTIONS, PHASE_CAPS, PROJECT_ID,
                                          REPORT, SAMPLE_ROLLOUTS, TEST_STATES,
                                          audit_all_diagnostics, budget_gate,
                                          checked_project, checked_state,
                                          diagnostic_pricing, request_key,
                                          sample_report)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v4-postbreak-pilot-state.json"
PILOT_STEPS = 10
PILOT_BATCH_SIZE = 2
PILOT_GROUP_SIZE = 8
NOMINAL_TRAIN_ROLLOUTS = PILOT_STEPS * PILOT_BATCH_SIZE * PILOT_GROUP_SIZE
# A planning allowance, not a provider-side stop. Covers 20x nominal train
# attempts for flat groups, failed attempts, staleness, and asynchronous work.
TRAIN_ROLLOUT_ALLOWANCE = 20 * NOMINAL_TRAIN_ROLLOUTS
# The explicit protocol has at most four eight-task validation rounds at one
# trajectory per task; reserve twice that count for unexpected repeats.
VALIDATION_ROLLOUT_ALLOWANCE = 2 * 4 * TEST_STATES
PRICE_MULTIPLIER = Decimal("3")
OPTIMIZER_ALLOWANCE = Decimal("10")
PILOT_CAP = PHASE_CAPS["future_pilot_reserve"]

TRAIN_OPTIONS = {
    **{key: value for key, value in EVAL_OPTIONS.items()
       if not key.startswith("val_")},
    "algorithm": "gspo", "num_steps": PILOT_STEPS,
    "batch_size": PILOT_BATCH_SIZE, "group_size": PILOT_GROUP_SIZE,
    "max_concurrent_trajectories": 16,
    "learning_rate": 1e-5, "lr_warmup_steps": 2,
    "lr_hold_steps": PILOT_STEPS, "lr_min_ratio": .1,
    "val_interval_steps": 5, "val_num_tasks": TEST_STATES,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": TEST_STATES,
    "val_reasoning_effort": "off", "val_temperature": 1.0,
    "val_top_p": 1.0, "val_max_output_tokens_per_turn": 1024,
    "val_max_output_tokens_per_trajectory": 4096,
    "val_max_turns_per_trajectory": 4,
    "val_trajectory_timeout_seconds": 3600,
    "load_weights_only": True,
}

REQUIRED_NATIVE_GATES = frozenset({
    "all_256_native_env_done", "at_least_95_percent_schema_valid",
    "at_least_seven_train_states_with_clean_material_variation",
    "at_least_seven_train_states_with_clean_terminal_winner_variation",
    "at_least_seven_train_states_with_joint_clean_signal",
    "at_least_three_clean_material_states_per_scenario",
    "at_least_three_clean_winner_states_per_scenario",
    "at_least_three_joint_clean_signal_states_per_scenario",
    "physical_clean_defense_in_two_train_one_test_state",
    "useful_side_spin_in_two_train_one_test_state",
})


def options_sha256() -> str:
    encoded = json.dumps(TRAIN_OPTIONS, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def display_name(eval_id: str) -> str:
    return f"V4 post-break GSPO10 step49 screen-{eval_id[-8:]}"


def request_identity(screen: dict) -> dict:
    return {"spec_name": screen["spec_name"],
            "project_id": PROJECT_ID, "model": MODEL,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": screen["runtime_sha256"],
            "bench_id": screen["bench_id"], "eval_id": screen["eval_id"],
            "cloud_runtime_content_hash": screen["cloud_runtime_content_hash"],
            "sample_report_sha256": screen["sample_report_sha256"],
            "train_options_sha256": options_sha256()}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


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


def checked_pilot_state(screen: dict) -> dict:
    expected = request_identity(screen)
    saved = read_state()
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved v4 pilot state has a different {key}")
    return {**expected, **saved}


def verify_native_report(client, screen: dict, path: Path = REPORT) -> dict:
    """Repeat all 256 exact native Game.play/reward/prompt checks before launch."""
    require(screen.get("bench_id") and screen.get("eval_id") and
            screen.get("sample_report_sha256") and path.is_file(),
            "Pinned v4 native sample report is required")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == screen["sample_report_sha256"],
            "V4 sample report differs from its saved SHA-256")
    local = json.loads(raw)
    require(local.get("version") == "diverse-v4-postbreak-native-sample-v1" and
            local.get("bench_id") == screen["bench_id"] and
            local.get("eval_id") == screen["eval_id"] and
            local.get("checkpoint_id") == SOURCE_CHECKPOINT_ID and
            local.get("runtime_sha256") == screen["runtime_sha256"] and
            local.get("cloud_runtime_content_hash") ==
            screen["cloud_runtime_content_hash"],
            "V4 report identity differs from uploaded source/checkpoint/runtime")
    summary = local.get("summary", {})
    gates = summary.get("gates", {})
    require(set(gates) == REQUIRED_NATIVE_GATES and
            all(value is True for value in gates.values()) and
            summary.get("passes") is True and
            summary.get("native_rollouts") == SAMPLE_ROLLOUTS and
            len(local.get("rows", [])) == SAMPLE_ROLLOUTS,
            "V4 native sample failed one or more predeclared signal gates")
    fresh = sample_report(client, screen["bench_id"], screen["eval_id"])
    # The v3 comparison is descriptive. All v4 native identities, rows,
    # physical rewards, prompt contents, and gates must match byte-decoded data.
    local.pop("v3_same_states_comparison", None)
    require(fresh == local and fresh["summary"]["passes"] is True,
            "Fresh native physical replay differs from pinned v4 report")
    return fresh


def pilot_projection(diag_pricing: dict, sample_bill: object) -> dict:
    """Reserve 20x train attempts, 2x validation rounds, and a 3x price pad."""
    bill = amount(sample_bill)
    require(bill > 0, "Posted positive v4 sample bill is required")
    require(bill <= PHASE_CAPS["sample"],
            "Posted v4 sample bill exceeded its two-credit sample allowance")
    require(diag_pricing.get("passes_sample_cap") is True,
            "Posted v4 diagnostic bills fail their screen price cap")
    diagnostic_total = amount(diag_pricing["posted_diagnostic_total_credits"])
    require(diagnostic_total <= PHASE_CAPS["diagnostic"],
            "Posted v4 diagnostic bills exceeded their held allowance")
    largest_diagnostic = amount(diag_pricing["largest_diagnostic_bill_credits"])
    require(largest_diagnostic > 0, "Positive posted diagnostic bills required")
    unit = max(bill / SAMPLE_ROLLOUTS, largest_diagnostic)
    estimated = (PRICE_MULTIPLIER * unit *
                 (TRAIN_ROLLOUT_ALLOWANCE + VALIDATION_ROLLOUT_ALLOWANCE) +
                 OPTIMIZER_ALLOWANCE)
    return {
        "posted_v4_sample_bill_credits": str(bill),
        "posted_v4_diagnostic_total_credits": str(diagnostic_total),
        "conservative_unit_credits": str(unit),
        "price_multiplier": str(PRICE_MULTIPLIER),
        "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
        "train_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
        "validation_rollout_allowance": VALIDATION_ROLLOUT_ALLOWANCE,
        "optimizer_allowance_credits": str(OPTIMIZER_ALLOWANCE),
        "estimated_pilot_credits": str(estimated),
        "pilot_reserve_credits": str(PILOT_CAP),
        "passes": estimated <= PILOT_CAP,
        "provider_dollar_or_rollout_autostop": False,
    }


def verify_existing_run(run, screen: dict) -> None:
    require(run.agent_id == PROJECT_ID and run.bench_id == screen["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == SOURCE_CHECKPOINT_ID and
            run.display_name == display_name(screen["eval_id"]) and
            all(getattr(run.options, key, None) == value
                for key, value in TRAIN_OPTIONS.items()),
            "Existing v4 pilot run differs from pinned request")


def find_existing_run(client, screen: dict):
    name = display_name(screen["eval_id"])
    matches = [run for run in client.rl.runs.list(screen["bench_id"], limit=100)
               if run.display_name == name]
    require(len(matches) <= 1,
            "Multiple same-name v4 pilot runs exist; inspect before retrying")
    if matches:
        verify_existing_run(matches[0], screen)
        return matches[0]
    return None


def preflight(client, screen: dict, wallet_balance: object,
              wallet_checked_at: str | None, report_path: Path = REPORT) -> dict:
    # The wallet is the provider UI balance, already net of posted charges.
    wallet, quote = budget_gate(wallet_balance, wallet_checked_at,
                                "future_pilot_reserve")
    verify_native_report(client, screen, report_path)
    diagnostics = audit_all_diagnostics(client, screen)
    _, by_run = posted_costs(client)
    pricing = diagnostic_pricing(diagnostics["rows"], by_run)
    require(screen["eval_id"] in by_run,
            "V4 native sample bill has not posted")
    projection = pilot_projection(pricing, by_run[screen["eval_id"]])
    require(projection["passes"],
            f"V4 pilot projects above the 70-credit reserve: {projection}")
    # A long replay can age a once-fresh wallet. Check again immediately
    # before allowing a paid request.
    fresh_wallet(wallet, wallet_checked_at)
    return {"wallet_gate": quote, "cost_projection": projection,
            "native_sample_report_sha256": screen["sample_report_sha256"],
            "bench_id": screen["bench_id"], "eval_id": screen["eval_id"],
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "options_sha256": options_sha256()}


def watchdog_snapshot(client, screen: dict, pilot_id: str) -> dict:
    run = client.rl.runs.retrieve(pilot_id)
    verify_existing_run(run, screen)
    progress = client.rl.runs.progress(pilot_id)
    attempts = list(client.trajectories.list(training_run_id=pilot_id, limit=100))
    statuses = dict(Counter(item.status for item in attempts))
    _, by_run = posted_costs(client)
    posted = amount(by_run.get(pilot_id, 0))
    breached = len(attempts) > TRAIN_ROLLOUT_ALLOWANCE or posted > PILOT_CAP
    return {"pilot_id": pilot_id, "status": run.status,
            "completed_steps": progress.completed_steps,
            "total_steps": progress.total_steps,
            "attempted_training_rollouts": len(attempts),
            "trajectory_statuses": statuses,
            "posted_pilot_bill_credits": str(posted),
            "posted_bill_may_lag": True,
            "train_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
            "pilot_reserve_credits": str(PILOT_CAP),
            "breached": breached,
            "provider_dollar_or_rollout_autostop": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "preflight", "submit-pilot",
                                            "recover", "watchdog"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="Provider UI wallet check, ISO8601 UTC and ≤15 minutes old")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--cancel-on-limit", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"pilot_options": TRAIN_OPTIONS,
                          "pilot_options_sha256": options_sha256(),
                          "train_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
                          "validation_rollout_allowance": VALIDATION_ROLLOUT_ALLOWANCE,
                          "pilot_reserve_credits": str(PILOT_CAP),
                          "requires_passing_native_screen": True,
                          "requires_fresh_provider_wallet": True,
                          "requires_posted_v4_sample_and_diagnostic_bills": True,
                          "provider_dollar_or_rollout_autostop": False,
                          "no_cloud_resource_created": True}, indent=2))
        return
    screen = checked_state()
    if args.command in {"preflight", "submit-pilot"}:
        require(args.wallet_balance is not None and
                args.wallet_checked_at is not None,
                "Fresh provider UI --wallet-balance and --wallet-checked-at are required")
        budget_gate(args.wallet_balance, args.wallet_checked_at,
                    "future_pilot_reserve")
    client = checked_client()
    checked_project(client)
    links = PlatformLinks(ORG)
    if args.command == "recover":
        # Read-only provider discovery handles an ambiguous submit response
        # without requiring a second wallet quote or making a paid request.
        with locked_state():
            saved = checked_pilot_state(screen)
            if saved.get("pilot_id"):
                run = client.rl.runs.retrieve(saved["pilot_id"])
                verify_existing_run(run, screen)
                existing = True
            else:
                run = find_existing_run(client, screen)
                require(run is not None, "No matching v4 pilot run exists")
                saved["pilot_id"] = run.training_run_id
                write_state(saved)
                existing = True
        print(json.dumps({"pilot_id": run.training_run_id,
                          "existing": existing, "status": run.status,
                          "url": links.training(run.training_run_id),
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "watchdog":
        saved = checked_pilot_state(screen)
        pilot_id = saved.get("pilot_id")
        require(bool(pilot_id), "No v4 pilot ID to monitor")
        snapshot = watchdog_snapshot(client, screen, pilot_id)
        if (snapshot["breached"] and args.cancel_on_limit and
                snapshot["status"] not in {"succeeded", "failed", "cancelled"}):
            client.rl.runs.cancel(pilot_id)
            snapshot["cancellation_requested"] = True
        else:
            snapshot["cancellation_requested"] = False
        snapshot["url"] = links.training(pilot_id)
        print(json.dumps(snapshot, indent=2))
        return
    evidence = preflight(client, screen, args.wallet_balance,
                         args.wallet_checked_at, args.report)
    if args.command == "preflight":
        print(json.dumps({**evidence, "no_cloud_resource_created": True}, indent=2))
        return
    with locked_state():
        saved = checked_pilot_state(screen)
        if saved.get("pilot_id"):
            run = client.rl.runs.retrieve(saved["pilot_id"])
            verify_existing_run(run, screen)
            print(json.dumps({"pilot_id": saved["pilot_id"], "existing": True,
                              "url": links.training(saved["pilot_id"])}, indent=2))
            return
        remote = find_existing_run(client, screen)
        if remote is None:
            # The idempotency key permits safe replay after an ambiguous SDK
            # timeout; the exact options, source, screen, and runtime are pinned.
            key = request_key(
                f"pilot10/{screen['bench_id']}/{screen['eval_id']}/{options_sha256()}",
                screen["runtime_sha256"])
            fresh_wallet(args.wallet_balance, args.wallet_checked_at)
            receipt = client.rl.train(
                bench_id=screen["bench_id"], base_model_slug=MODEL,
                parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                options=TRAIN_OPTIONS,
                display_name=display_name(screen["eval_id"]),
                idempotency_key=key)
            pilot_id = receipt.training_run_id
            existing = False
        else:
            pilot_id = remote.training_run_id
            existing = True
        saved.update(pilot_id=pilot_id,
                     pilot_wallet_at_submit=str(amount(args.wallet_balance)),
                     pilot_cost_projection=evidence["cost_projection"],
                     pilot_request_options_sha256=options_sha256())
        write_state(saved)
    print(json.dumps({"pilot_id": pilot_id, "existing": existing,
                      "url": links.training(pilot_id), **evidence,
                      "warning": ("Trajectory has no provider dollar or total rollout "
                                  "autostop; run watchdog from an always-on monitor.")},
                     indent=2))


if __name__ == "__main__":
    main()
