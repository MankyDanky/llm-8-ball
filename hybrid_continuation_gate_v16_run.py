"""Explicit, resumable cloud gate for a v4-continuation checkpoint; import is offline.

Run ``plan`` first. Cloud mutations require the final optimizer-updated
checkpoint from the pinned v4 continuation and a fresh sf-hackathon wallet quote.
The confirmation fixtures are packaged and uploaded only after the native
16-game development audit passes. This file never changes the playable bot.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (ORG, checked_client, posted_costs,
                              source_checkpoint, verify_deployment)
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from diverse_collection_v4_pilot import (PILOT_STEPS, verify_existing_run as
                                          verify_pilot_run)
from diverse_collection_v4_continuation import (
    STEPS, TRAIN_OPTIONS, options_sha256, verify_continuation_run,
)
from diverse_collection_v4_screen import checked_state
from hybrid_continuation_gate_v16.openings import game_identities
from hybrid_continuation_gate_v16.harness import (MODEL, PROJECT_ID,
                                                STEP49_CHECKPOINT_ID)
from hybrid_continuation_gate_v16.packaging import runtime_digest, stage_runtime
from hybrid_continuation_gate_v16.report import audit_case, read_run, task_map
from hybrid_continuation_gate_v16.spec import OPTIONS, SPEC_NAME, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-hybrid-continuation-gate-v16-state.json"
CONTINUATION_STATE = ROOT / ".trajectory-diverse-v4-continuation-state.json"
TRAIN_ID = "trn_9ed4c854167c4ebfa5bcb15b7c52bcfd"
EXPECTED_RUNTIME = {
    "dev": "4ea64d2a8c99bcbe2e9125d29f7f1b32dea67fd5355464ce94be503877a61c83",
    "confirm": "9bcdbc885eb43d5271f361714114cf0f020edac7606f28b1b107d701354cb63e",
}
REPORT = {stage: ROOT / f"hybrid_continuation_gate_v16_{stage}_report.json"
          for stage in SPEC_NAME}
DIAGNOSTICS = {
    "post-0": ("post", 3_810_000_000, 0),
    "post-1": ("post", 3_810_000_000, 1),
    "break-0": ("break", 3_820_000_000, 0),
    "break-1": ("break", 3_820_000_000, 1),
}

# From CREDIT_BUDGET_2026_11_27.md. These are planning holds, never
# provider-enforced dollar stops. The wallet is already net of posted charges;
# do not subtract the organization billing ledger from it again.
HOLDS = {"sft_unsettled": Decimal("89.0928"),
         "independent_evaluations": Decimal("100"),
         "unspent_margin": Decimal("150"),
         "prior_prompt_smoke": Decimal("0.22"),
         "v4_pilot": Decimal("70"),
         "conditional_longer_training": Decimal("100")}
STAGE_CAPS = {"diagnostic": Decimal("2"), "upload-dev": Decimal("2"),
              "submit-dev": Decimal("5"), "upload-confirm": Decimal("2"),
              "submit-confirm": Decimal("55")}
HISTORICAL_200_GAME_CREDITS = Decimal("17.37907528")
# RUNS.md records about 0.7173 credits of Qwen deployment tokens over a
# separate 200-game match. Allow 0.9 credits per 200 games before the 3x pad.
FROZEN_DEPLOYMENT_PER_GAME_PAD = Decimal("0.0045")
PRICE_MULTIPLIER = Decimal("3")
# Require two stable observations of the completed pilot training bill and
# first game gate bills before releasing their old planning caps. A fresh
# wallet must reflect those posted charges; never subtract them twice. The
# forward reserve includes this gate, an exact-live-protocol gate, GPT/Claude,
# both v5 screens, the 150-credit margin, and separate one-credit tails for
# late pilot and first-gate charges.
NEW_GATE_CAP = sum(STAGE_CAPS.values(), Decimal(0))
GPT_CLAUDE_RESERVE = Decimal("31")
# An additional, unsubmitted gate must compare the pilot with the exact
# league-v4/4096 protocol served on live port 8767 before any replacement.
LIVE_PROTOCOL_GATE_HOLD = Decimal("66")
PILOT_UNPOSTED_RESERVE = Decimal("1")
PILOT_TRAINING_TAIL_RESERVE = Decimal("1")
V5_SCREEN_ALLOWANCE = Decimal("2")
SEEDED_V5_MINI_SCREEN_HOLD = Decimal("2")
WALLET_ANCHOR = Decimal("542.04")
NON_EVAL_HOLDS = sum((value for key, value in HOLDS.items()
                      if key != "independent_evaluations"), Decimal(0))
FRESH_WALLET_FLOOR = (NON_EVAL_HOLDS + V5_SCREEN_ALLOWANCE +
                      SEEDED_V5_MINI_SCREEN_HOLD +
                      NEW_GATE_CAP + GPT_CLAUDE_RESERVE +
                      LIVE_PROTOCOL_GATE_HOLD +
                      PILOT_UNPOSTED_RESERVE)
RECONCILED_WALLET_FLOOR = (FRESH_WALLET_FLOOR - HOLDS["v4_pilot"] +
                           PILOT_TRAINING_TAIL_RESERVE)
PILOT_RECONCILIATION_MIN_SECONDS = 1800


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, value: dict) -> str:
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, path)
    return _sha(raw)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_state() -> dict:
    saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(isinstance(saved, dict), "Gate state must be an object")
    for key, expected in (("organization", ORG), ("project_id", PROJECT_ID),
                          ("model", MODEL), ("training_run_id", TRAIN_ID),
                          ("step49_checkpoint_id", STEP49_CHECKPOINT_ID),
                          ("runtime_sha256", EXPECTED_RUNTIME)):
        require(saved.get(key, expected) == expected, f"Gate state changed {key}")
    return saved


def save_state(saved: dict) -> None:
    saved.update(organization=ORG, project_id=PROJECT_ID, model=MODEL,
                 training_run_id=TRAIN_ID, step49_checkpoint_id=STEP49_CHECKPOINT_ID,
                 runtime_sha256=EXPECTED_RUNTIME)
    _write_json(STATE, saved)


def request_key(stage: str, operation: str, checkpoint_id: str) -> str:
    encoded = f"{ORG}/{PROJECT_ID}/{TRAIN_ID}/{checkpoint_id}/{stage}/"
    encoded += f"{EXPECTED_RUNTIME[stage]}/{operation}"
    return str(uuid5(NAMESPACE_URL, encoded))


def local_runtime(stage: str) -> str:
    require(stage in SPEC_NAME, "Unknown game gate stage")
    with tempfile.TemporaryDirectory(prefix=f"pool-v16-{stage}-plan-") as folder:
        digest = runtime_digest(stage_runtime(folder, stage=stage))
    require(digest == EXPECTED_RUNTIME[stage],
            f"Frozen {stage} runtime changed: {digest}")
    require(len(build_spec(stage).tasks) == len(game_identities(stage)),
            "Game gate task count changed")
    return digest


def plan() -> dict:
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "training_run_id": TRAIN_ID, "source_checkpoint_id": STEP49_CHECKPOINT_ID,
            "runtime_sha256": {stage: local_runtime(stage) for stage in SPEC_NAME},
            "games": {stage: len(game_identities(stage)) for stage in SPEC_NAME},
            "options": OPTIONS, "stage_caps_credits":
                {key: str(value) for key, value in STAGE_CAPS.items()},
            "new_gate_cap_credits": str(NEW_GATE_CAP),
            "protected_non_evaluation_holds_credits": str(NON_EVAL_HOLDS),
            "gpt_claude_reserve_credits": str(GPT_CLAUDE_RESERVE),
            "exact_live_protocol_game_gate_hold_credits":
                str(LIVE_PROTOCOL_GATE_HOLD),
            "v5_screen_allowance_credits": str(V5_SCREEN_ALLOWANCE),
            "seeded_v5_mini_screen_hold_credits": str(SEEDED_V5_MINI_SCREEN_HOLD),
            "first_gate_unposted_tail_reserve_credits":
                str(PILOT_UNPOSTED_RESERVE),
            "fresh_wallet_floor_credits": str(FRESH_WALLET_FLOOR),
            "fresh_wallet_floor_after_stable_pilot_bill_credits":
                str(RECONCILED_WALLET_FLOOR),
            "wallet_anchor_credits_reference_only": str(WALLET_ANCHOR),
            "posted_first_gate_bill_subtracted_again": False,
            "requires_completed_pilot_gate_and_two_stable_bill_snapshots": True,
            "requires_fresh_wallet_at_paid_stage": True,
            "no_cloud_resource_created": True}


def checked_candidate(client, saved: dict, checkpoint_id: str) -> dict:
    """Select step 10 or 20 by the predeclared held-out score rule."""
    require(checkpoint_id and checkpoint_id != STEP49_CHECKPOINT_ID,
            "Select a trained continuation checkpoint")
    continuation = json.loads(CONTINUATION_STATE.read_text())
    screen = checked_state()
    require(continuation.get("training_run_id") == TRAIN_ID and
            continuation.get("project_id") == PROJECT_ID and
            continuation.get("model") == MODEL and
            continuation.get("bench_id") == screen["bench_id"] and
            continuation.get("pilot_checkpoint_id") ==
            "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684" and
            continuation.get("train_options_sha256") == options_sha256(),
            "Local v4 continuation receipt changed or is incomplete")
    run = client.rl.runs.retrieve(TRAIN_ID)
    verify_continuation_run(run, screen)
    require(run.training_run_id == TRAIN_ID and
            run.status == "succeeded",
            "Pinned v4 continuation has not succeeded")
    progress = client.rl.runs.progress(TRAIN_ID)
    require(progress.completed_steps == STEPS and progress.total_steps == STEPS,
            "Continuation lacks all 20 optimizer steps")
    metrics = list(client.rl.runs.list_step_metrics(TRAIN_ID))
    require(sorted(row.step for row in metrics) == list(range(1, STEPS + 1)),
            "Continuation lacks posted metrics for every optimizer step")
    heldout = list(client.rl.rewards.list_held_out_rewards(TRAIN_ID))
    require(sorted(row.step for row in heldout) == [0, 10, 20] and
            all(row.round_completed is True and
                row.expected_samples == 8 and row.completed_samples == 8 and
                row.failed_samples == 0 and row.cancelled_samples == 0
                for row in heldout),
            "Continuation held-out rounds are incomplete")
    rewards = {row.step: row.held_out_reward for row in heldout}
    require(all(type(value) in (int, float) and math.isfinite(value)
                for value in rewards.values()),
            "Continuation held-out scores are not finite")
    selected_step = 10 if rewards[10] >= rewards[20] else 20
    matches = [item for item in client.rl.checkpoints.list(TRAIN_ID)
               if item.checkpoint_id == checkpoint_id]
    require(len(matches) == 1, "Candidate checkpoint is outside the v4 continuation")
    checkpoint = matches[0]
    step = checkpoint.step_index
    require(checkpoint.training_run_id == TRAIN_ID and
            checkpoint.base_model_slug == MODEL and checkpoint.is_deployable and
            type(step) is int and step == selected_step,
            "Candidate must be the preselected step-10/20 checkpoint")
    exact = client.rl.checkpoints.retrieve(TRAIN_ID, step_index=step)
    require(exact.checkpoint_id == checkpoint_id and
            exact.training_run_id == TRAIN_ID and exact.is_deployable,
            "Optimizer step does not resolve to the selected checkpoint")
    require(saved.get("candidate_checkpoint_id", checkpoint_id) == checkpoint_id and
            saved.get("candidate_step", step) == step,
            "Game gate is already pinned to another candidate")
    return {"candidate_checkpoint_id": checkpoint_id, "candidate_step": step,
            "candidate_training_id": TRAIN_ID,
            "continuation_bench_id": continuation["bench_id"],
            "continuation_train_options_sha256":
                continuation["train_options_sha256"],
            "selection_method": "higher completed same-eight-task held-out reward; tie step10",
            "selection_heldout_step10": rewards[10],
            "selection_heldout_step20": rewards[20]}


def checked_cloud(client, saved: dict) -> dict:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    verify_deployment(client, PROJECT_ID)
    source_checkpoint(client, PROJECT_ID)
    require(saved.get("candidate_checkpoint_id"), "Select a candidate first")
    identity = checked_candidate(client, saved, saved["candidate_checkpoint_id"])
    for key, value in identity.items():
        require(saved.get(key, value) == value, f"Candidate binding changed {key}")
    return identity


def projection(stage: str, dev_bill: object | None = None) -> Decimal:
    if stage == "upload-dev" or stage == "upload-confirm":
        return STAGE_CAPS[stage]
    per_game = HISTORICAL_200_GAME_CREDITS / 200
    if dev_bill is not None:
        per_game = max(per_game, amount(dev_bill) / len(game_identities("dev")))
    count = len(DIAGNOSTICS) if stage == "diagnostic" else len(game_identities(
        "dev" if stage == "submit-dev" else "confirm"))
    return PRICE_MULTIPLIER * (per_game + FROZEN_DEPLOYMENT_PER_GAME_PAD) * count


def pilot_bill_snapshot(client, *, now: datetime | None = None) -> dict:
    """Observe the finished pilot and v14 gate with source-identified bills."""
    import hybrid_checkpoint_gate_v14_run as earlier

    state = earlier.read_state()
    dev = state.get("evals", {}).get("dev", {}).get("eval_id")
    confirm = state.get("evals", {}).get("confirm", {}).get("eval_id")
    record = state.get("reports", {}).get("confirm", {})
    path = earlier.REPORT["confirm"]
    require(dev and confirm and path.is_file() and
            record.get("sha256") == _sha(path.read_bytes()) and
            record.get("eval_id") == confirm and
            record.get("checkpoint_id") == state.get("candidate_checkpoint_id"),
            "The first gate needs its complete pinned native confirmation report")
    report = json.loads(path.read_text())
    require(report.get("run_id") == confirm and
            report.get("bench_id") == state.get("specs", {}).get("confirm", {}).get("bench_id") and
            report.get("candidate_checkpoint_id") == state.get("candidate_checkpoint_id") and
            report.get("native_env_done") == 200 and
            report.get("failed_rollouts") == 0 and
            len(report.get("rows", [])) == 200 and
            report.get("promotion", {}).get("games") == 200,
            "The first gate native report is incomplete")
    run = client.evals.runs.retrieve(confirm)
    progress = client.evals.runs.progress(confirm)
    live = progress.live
    require(run.status == "completed" and run.bench_id == report["bench_id"] and
            run.parent_checkpoint_id == report["candidate_checkpoint_id"] and
            run.total_rollouts == 200 and progress.total_rollouts == 200 and
            progress.terminal_rollouts == 200 and live is not None and
            live.scored_rollouts == 200 and live.failed_rollouts == 0 and
            live.cancelled_rollouts == 0,
            "The first gate cloud run is not fully complete")
    _ledger_total, by_run = posted_costs(client)
    pilot_state = json.loads(earlier.PILOT_STATE.read_text())
    require(pilot_state.get("pilot_id") == earlier.PILOT_ID and
            pilot_state.get("bench_id") and pilot_state.get("eval_id") and
            pilot_state.get("project_id") == PROJECT_ID,
            "Pinned pilot training receipt is incomplete")
    pilot_run = client.rl.runs.retrieve(earlier.PILOT_ID)
    verify_pilot_run(pilot_run, pilot_state)
    pilot_progress = client.rl.runs.progress(earlier.PILOT_ID)
    require(pilot_run.training_run_id == earlier.PILOT_ID and
            pilot_run.status == "succeeded" and
            pilot_progress.completed_steps == PILOT_STEPS and
            pilot_progress.total_steps == PILOT_STEPS,
            "Pilot training is not terminal with all optimizer steps")
    pilot_training_bill = amount(by_run.get(earlier.PILOT_ID, 0))
    require(pilot_training_bill > 0,
            "Completed pilot training bill has not posted")
    require(dev in by_run and confirm in by_run and
            amount(by_run[dev]) > 0 and amount(by_run[confirm]) > 0,
            "The first gate's development and confirmation bills must both post")
    ids = {"dev": dev, "confirm": confirm}
    ids.update({f"diagnostic-{case}": item["diagnostic_id"]
                for case, item in state.get("diagnostics", {}).items()})
    billed = {name: str(amount(by_run.get(resource_id, 0)))
              for name, resource_id in ids.items()}
    total = sum((Decimal(value) for value in billed.values()), Decimal(0))
    require(total > 0, "The first gate has no positive posted bill")
    return {"at": (now or datetime.now(timezone.utc)).isoformat(),
            "pilot_training_run_id": earlier.PILOT_ID,
            "pilot_training_posted_bill_credits": str(pilot_training_bill),
            "first_gate_confirm_eval_id": confirm,
            "first_gate_report_sha256": record["sha256"],
            "billed_resource_ids": ids, "posted_bills_credits": billed,
            "first_gate_posted_bill_credits": str(total),
            "first_gate_bill_already_net_of_fresh_wallet": True,
            "first_gate_unposted_tail_reserve_credits":
                str(PILOT_UNPOSTED_RESERVE)}


def record_pilot_bill(saved: dict, observation: dict) -> dict:
    """A changed bill restarts the 30-minute reconciliation window."""
    rows = list(saved.get("pilot_bill_observations", []))
    signature = {key: observation[key] for key in
                 ("pilot_training_run_id", "pilot_training_posted_bill_credits",
                  "first_gate_confirm_eval_id", "first_gate_report_sha256",
                  "billed_resource_ids", "posted_bills_credits")}
    if not rows or any(rows[-1].get(key) != value for key, value in signature.items()):
        rows = [observation]
    else:
        first = datetime.fromisoformat(rows[0]["at"])
        current = datetime.fromisoformat(observation["at"])
        if (current - first).total_seconds() >= PILOT_RECONCILIATION_MIN_SECONDS:
            rows = [rows[0], observation]
    saved["pilot_bill_observations"] = rows
    return {"stable_snapshots": len(rows),
            "reconciled": len(rows) == 2,
            "first_gate_posted_bill_credits":
                observation["first_gate_posted_bill_credits"],
            "pilot_training_posted_bill_credits":
                observation["pilot_training_posted_bill_credits"],
            "first_gate_bill_subtracted_from_wallet_again": False}


def reconciled_pilot_bill(client, saved: dict,
                          *, now: datetime | None = None) -> tuple[Decimal, Decimal]:
    rows = saved.get("pilot_bill_observations", [])
    require(len(rows) == 2, "First gate bill needs two stable snapshots")
    first = datetime.fromisoformat(rows[0]["at"])
    second = datetime.fromisoformat(rows[1]["at"])
    require((second - first).total_seconds() >= PILOT_RECONCILIATION_MIN_SECONDS,
            "First gate bill snapshots are too close together")
    current = now or datetime.now(timezone.utc)
    require(-120 <= (current - second).total_seconds() <= 900,
            "First gate bill reconciliation is older than 15 minutes")
    latest = pilot_bill_snapshot(client, now=current)
    for key in ("pilot_training_run_id", "pilot_training_posted_bill_credits",
                "first_gate_confirm_eval_id", "first_gate_report_sha256",
                "billed_resource_ids", "posted_bills_credits",
                "first_gate_posted_bill_credits"):
        require(rows[0].get(key) == rows[1].get(key) == latest.get(key),
                f"First gate bill changed: {key}; reconcile again")
    pilot_bill = amount(latest["pilot_training_posted_bill_credits"])
    require(latest["pilot_training_run_id"] ==
            "trn_b07b1d247325418f84588877df4d80e2" and pilot_bill > 0,
            "Completed pilot training bill is not reconciled")
    return amount(latest["first_gate_posted_bill_credits"]), pilot_bill


def checked_wallet(wallet_balance: object, wallet_checked_at: str | None,
                   *, first_gate_posted_bill: Decimal,
                   pilot_training_posted_bill: Decimal = Decimal(0),
                   now: datetime | None = None) -> Decimal:
    wallet = fresh_wallet(wallet_balance, wallet_checked_at, now=now)
    require(first_gate_posted_bill > 0,
            "The first gate needs a positive stable posted bill")
    require(wallet <= (WALLET_ANCHOR - first_gate_posted_bill -
                       pilot_training_posted_bill + Decimal("0.01")),
            "Fresh wallet has not reconciled the pilot and first gate posted bills "
            "against the 542.04-credit pre-run anchor; inspect wallet posting "
            "or documented new credits before paid submission")
    floor = (RECONCILED_WALLET_FLOOR if pilot_training_posted_bill > 0 else
             FRESH_WALLET_FLOOR)
    require(wallet >= floor,
            f"Fresh wallet {wallet} is below {floor} credits "
            "needed for all non-evaluation holds, both v5 screens, the "
            "second gate, GPT/Claude, and a delayed first-gate bill reserve")
    return wallet


def budget_quote(wallet_balance: object, wallet_checked_at: str | None,
                 *, stage: str, first_gate_posted_bill: Decimal,
                 pilot_training_posted_bill: Decimal = Decimal(0),
                 dev_bill: object | None = None,
                 now: datetime | None = None) -> dict:
    require(stage in STAGE_CAPS, "Unknown paid gate stage")
    wallet = checked_wallet(wallet_balance, wallet_checked_at,
                            first_gate_posted_bill=first_gate_posted_bill,
                            pilot_training_posted_bill=pilot_training_posted_bill,
                            now=now)
    floor = (RECONCILED_WALLET_FLOOR if pilot_training_posted_bill > 0 else
             FRESH_WALLET_FLOOR)
    non_eval_holds = (NON_EVAL_HOLDS - HOLDS["v4_pilot"] +
                      PILOT_TRAINING_TAIL_RESERVE
                      if pilot_training_posted_bill > 0 else NON_EVAL_HOLDS)
    projected = projection(stage, dev_bill)
    require(projected <= STAGE_CAPS[stage],
            f"{stage} projection exceeds its preallocated stage cap")
    return {"wallet_balance_credits": str(wallet),
            "wallet_checked_at": wallet_checked_at,
            "wallet_mode": "fresh",
            "protected_non_evaluation_holds_credits": str(non_eval_holds),
            "pilot_training_posted_bill_credits":
                str(pilot_training_posted_bill),
            "pilot_training_unposted_tail_reserve_credits":
                str(PILOT_TRAINING_TAIL_RESERVE if
                    pilot_training_posted_bill > 0 else HOLDS["v4_pilot"]),
            "first_gate_posted_bill_credits": str(first_gate_posted_bill),
            "first_gate_bill_already_net_of_fresh_wallet": True,
            "first_gate_unposted_tail_reserve_credits":
                str(PILOT_UNPOSTED_RESERVE),
            "v5_screen_allowance_credits": str(V5_SCREEN_ALLOWANCE),
            "seeded_v5_mini_screen_hold_credits": str(SEEDED_V5_MINI_SCREEN_HOLD),
            "new_gate_cap_credits": str(NEW_GATE_CAP),
            "gpt_claude_reserve_credits": str(GPT_CLAUDE_RESERVE),
            "exact_live_protocol_game_gate_hold_credits":
                str(LIVE_PROTOCOL_GATE_HOLD),
            "fresh_wallet_floor_credits": str(floor),
            "headroom_after_forward_reserves_credits":
                str(wallet - floor),
            "wallet_anchor_credits_reference_only": str(WALLET_ANCHOR),
            "anchor_less_posted_first_gate_bill_credits":
                str(WALLET_ANCHOR - first_gate_posted_bill -
                    pilot_training_posted_bill),
            "stage": stage, "stage_projection_credits": str(projected),
            "stage_cap_credits": str(STAGE_CAPS[stage]),
            "historical_200_game_reference_credits":
                str(HISTORICAL_200_GAME_CREDITS),
            "existing_evaluation_hold_reconciled_with_fresh_wallet": True,
            "posted_ledger_subtracted_again": False,
            "provider_dollar_or_rollout_autostop": False}


def uploaded_spec(client, saved: dict, stage: str) -> tuple[str, str]:
    record = saved.get("specs", {}).get(stage, {})
    bench_id = record.get("bench_id")
    require(bench_id, f"Upload the {stage} spec first")
    spec = client.specs.retrieve(bench_id)
    ready = client.specs.retrieve_readiness(bench_id)
    require(spec.agent_id == PROJECT_ID and spec.name == SPEC_NAME[stage] and
            ready.ready, f"{stage} spec is not the exact ready project spec")
    _mapping, cloud_hash = task_map(client, bench_id, stage)
    require(record.get("cloud_runtime_content_hash") == cloud_hash and
            record.get("runtime_sha256") == EXPECTED_RUNTIME[stage],
            f"{stage} runtime differs from pinned upload")
    return bench_id, cloud_hash


def verify_existing_eval(client, saved: dict, stage: str) -> None:
    record = saved.get("evals", {}).get(stage, {})
    require(record.get("eval_id") and
            record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
            "Existing evaluation has no pinned candidate")
    run = client.evals.runs.retrieve(record["eval_id"])
    require(run.agent_id == PROJECT_ID and
            run.bench_id == saved["specs"][stage]["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == saved["candidate_checkpoint_id"] and
            run.training_run_id == TRAIN_ID and
            run.deployment_id is None and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in OPTIONS.items()),
            "Existing evaluation differs from the pinned checkpoint request")


def diagnostic_audit(client, diagnostic_id: str, case: str) -> dict:
    status = client.diagnostics.get_status(diagnostic_id)
    require(status.status == "completed", f"Diagnostic {case} is not complete")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    require(not report.failure and report.base_model_slug == MODEL and
            len(report.tasks or []) == 1, f"Diagnostic {case} failed")
    item = report.tasks[0]
    require(item.status == "completed" and
            item.termination_reason == "ENV_DONE" and
            item.reward in (0.0, 0.5, 1.0) and not item.failure and
            item.trajectory_id, f"Diagnostic {case} lacks a native game")
    row = audit_case(client, item, DIAGNOSTICS[case], "dev")
    require(row["shots"] > 0, f"Diagnostic {case} played no physical shot")
    return {"diagnostic_id": diagnostic_id, "case": case,
            "trajectory_id": item.trajectory_id, "outcome": row["outcome"],
            "shots": row["shots"]}


def require_diagnostics(client, saved: dict) -> list[dict]:
    records = saved.get("diagnostics", {})
    require(set(records) == set(DIAGNOSTICS),
            "Four dev diagnostics are required")
    return [diagnostic_audit(client, records[case].get("diagnostic_id"), case)
            for case in DIAGNOSTICS]


def audited_dev(client, saved: dict) -> dict:
    bench_id, cloud_hash = uploaded_spec(client, saved, "dev")
    record = saved.get("evals", {}).get("dev", {})
    run_id = record.get("eval_id")
    require(run_id, "Submit the development evaluation first")
    report = read_run(client, bench_id, run_id, stage="dev",
                      candidate_checkpoint_id=saved["candidate_checkpoint_id"],
                      expected_runtime_hash=cloud_hash)
    require(record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
            "Development evaluation used another checkpoint")
    summary = report["promotion"]
    # Sixteen games are a wiring/price screen, too small for a skill decision.
    # read_run already fails closed on any missing/failed/changed native game.
    passed = report["native_env_done"] == 16 and report["failed_rollouts"] == 0
    report["development_screen"] = {"passed": bool(passed),
                                     "criteria": "16/16 native games physically replayed; no failed rollout",
                                     "candidate_score_diagnostic_only":
                                         summary["candidate_score"]}
    return report


def require_dev_pass(client, saved: dict) -> dict:
    record = saved.get("reports", {}).get("dev", {})
    path = REPORT["dev"]
    require(path.is_file() and record.get("sha256") == _sha(path.read_bytes()),
            "Pinned native development report is missing or changed")
    fresh = audited_dev(client, saved)
    # Physical game rows contain tuples (groups and pocket events); the saved
    # JSON report necessarily stores these as arrays.
    normalized = json.loads(json.dumps(fresh))
    require(json.loads(path.read_text()) == normalized and
            fresh["development_screen"]["passed"],
            "Development native replay failed its screen")
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "select",
                                            "reconcile-pilot", "diagnose",
                                            "audit-diagnostics", "upload-dev",
                                            "submit-dev", "report-dev",
                                            "upload-confirm", "submit-confirm",
                                            "report-confirm"))
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--case", choices=tuple(DIAGNOSTICS))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="Fresh provider wallet timestamp in ISO8601 UTC; prior user snapshots are not accepted")
    parser.add_argument("--paid", action="store_true",
                        help="Required only for explicit paid diagnostics/uploads/evaluations")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read_state(), indent=2))
        return
    stage = "confirm" if "confirm" in args.command else "dev"
    local_runtime(stage)
    with locked_state():
        saved = read_state()
        client = checked_client()
        links = PlatformLinks(ORG)
        if args.command == "reconcile-pilot":
            require(client.organizations.retrieve_current()["organization_key"] == ORG,
                    "Wrong Trajectory organization")
            observation = pilot_bill_snapshot(client)
            outcome = record_pilot_bill(saved, observation)
            save_state(saved)
            print(json.dumps({**outcome, "observation": observation,
                              "no_cloud_resource_created": True}, indent=2))
            return
        if args.command == "select":
            require(args.checkpoint_id, "select requires --checkpoint-id")
            verify_deployment(client, PROJECT_ID)
            source_checkpoint(client, PROJECT_ID)
            saved.update(checked_candidate(client, saved, args.checkpoint_id))
            save_state(saved)
            print(json.dumps({"candidate_checkpoint_id": saved["candidate_checkpoint_id"],
                              "candidate_step": saved["candidate_step"],
                              "training_url": links.training(TRAIN_ID),
                              "no_cloud_resource_created": True}, indent=2))
            return
        checked_cloud(client, saved)
        if args.command == "audit-diagnostics":
            print(json.dumps(require_diagnostics(client, saved), indent=2))
            return
        if args.command in {"report-dev", "report-confirm"}:
            if stage == "dev":
                report = audited_dev(client, saved)
            else:
                require_dev_pass(client, saved)
                bench_id, cloud_hash = uploaded_spec(client, saved, "confirm")
                record = saved.get("evals", {}).get("confirm", {})
                require(record.get("eval_id") and
                        record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
                        "Confirmation evaluation is missing or changed")
                report = read_run(client, bench_id, record["eval_id"],
                                  stage="confirm",
                                  candidate_checkpoint_id=saved["candidate_checkpoint_id"],
                                  expected_runtime_hash=cloud_hash)
            report_sha = _write_json(REPORT[stage], report)
            saved.setdefault("reports", {})[stage] = {
                "sha256": report_sha, "eval_id": report["run_id"],
                "checkpoint_id": saved["candidate_checkpoint_id"]}
            save_state(saved)
            print(json.dumps({"report": str(REPORT[stage]),
                              "promotion": report["promotion"],
                              "development_screen": report.get("development_screen")},
                             indent=2))
            return
        require(args.wallet_balance is not None and args.wallet_checked_at,
                "Paid commands require a fresh provider wallet balance and timestamp")
        require(args.paid, "Explicit paid commands require --paid")
        first_gate_posted_bill, pilot_training_posted_bill = (
            reconciled_pilot_bill(client, saved))
        dev_bill = None
        if stage == "confirm":
            require_dev_pass(client, saved)
            _ledger_total, by_run = posted_costs(client)
            dev_id = saved["evals"]["dev"]["eval_id"]
            if amount(by_run.get(dev_id, 0)) > 0:
                dev_bill = by_run[dev_id]
            elif args.command == "submit-confirm":
                raise RuntimeError(
                    "Development evaluation bill must post before submitting confirmation")
        cost = budget_quote(args.wallet_balance, args.wallet_checked_at,
                            stage=args.command if args.command in STAGE_CAPS else "diagnostic",
                            first_gate_posted_bill=first_gate_posted_bill,
                            pilot_training_posted_bill=pilot_training_posted_bill,
                            dev_bill=dev_bill)
        if args.command == "diagnose":
            require(args.case, "diagnose requires --case")
            record = saved.setdefault("diagnostics", {}).setdefault(args.case, {})
            if not record.get("diagnostic_id"):
                require(not record.get("submitted"),
                        "Unkeyed diagnostic receipt is ambiguous; inspect before retry")
                record["submitted"] = True
                save_state(saved)
                with tempfile.TemporaryDirectory(prefix="pool-v16-diagnostic-") as folder:
                    root = stage_runtime(folder, stage="dev")
                    require(runtime_digest(root) == EXPECTED_RUNTIME["dev"],
                            "Diagnostic package changed")
                    task = task_spec("dev", *DIAGNOSTICS[args.case]).model_copy(
                        update={"runtime": DockerfileBuild("Dockerfile")})
                    checked_wallet(args.wallet_balance, args.wallet_checked_at,
                                   first_gate_posted_bill=first_gate_posted_bill,
                                   pilot_training_posted_bill=pilot_training_posted_bill)
                    receipt = start_task_diagnostic(
                        client, task, agent_id=PROJECT_ID, root=root,
                        base_model_slug=MODEL,
                        options={key: value for key, value in OPTIONS.items()
                                 if not key.startswith("val_")})
                record["diagnostic_id"] = receipt.benchmark_diagnostic_id
                save_state(saved)
            print(json.dumps({"diagnostic_id": record["diagnostic_id"],
                              "case": args.case, "budget": cost}, indent=2))
            return
        if args.command.startswith("upload-"):
            if stage == "dev":
                require_diagnostics(client, saved)
            record = saved.setdefault("specs", {}).setdefault(stage, {})
            if not record.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix=f"pool-v16-{stage}-upload-") as folder:
                    root = stage_runtime(folder, stage=stage)
                    require(runtime_digest(root) == EXPECTED_RUNTIME[stage],
                            "Upload package changed")
                    if record.get("operation_id"):
                        operation = get_operation(client, record["operation_id"])
                    else:
                        checked_wallet(args.wallet_balance, args.wallet_checked_at,
                                       first_gate_posted_bill=first_gate_posted_bill,
                                       pilot_training_posted_bill=pilot_training_posted_bill)
                        operation = start_push(
                            client, build_spec(stage), agent_id=PROJECT_ID,
                            root=root, build_images=True,
                            idempotency_key=request_key(
                                stage, "upload", saved["candidate_checkpoint_id"]))
                        record["operation_id"] = operation.id
                        save_state(saved)
                    result = operation.result(timeout=45 * 60)
                    record["bench_id"] = result.status.bench_id
                    record["runtime_sha256"] = EXPECTED_RUNTIME[stage]
                    save_state(saved)
            # Verify all remote tasks and pin this stage's own cloud hash.
            mapping, cloud_hash = task_map(client, record["bench_id"], stage)
            spec = client.specs.retrieve(record["bench_id"])
            require(spec.agent_id == PROJECT_ID and
                    client.specs.retrieve_readiness(record["bench_id"]).ready and
                    len(mapping) == len(game_identities(stage)) and
                    record.get("cloud_runtime_content_hash", cloud_hash) == cloud_hash,
                    "Uploaded spec is incomplete or changed")
            record["cloud_runtime_content_hash"] = cloud_hash
            save_state(saved)
            print(json.dumps({"bench_id": record["bench_id"],
                              "url": links.spec(PROJECT_ID, record["bench_id"]),
                              "runtime_sha256": EXPECTED_RUNTIME[stage],
                              "cloud_runtime_content_hash": cloud_hash,
                              "budget": cost}, indent=2))
            return
        if args.command.startswith("submit-"):
            if stage == "dev":
                require_diagnostics(client, saved)
            bench_id, _cloud_hash = uploaded_spec(client, saved, stage)
            record = saved.setdefault("evals", {}).setdefault(stage, {})
            if not record.get("eval_id"):
                checked_wallet(args.wallet_balance, args.wallet_checked_at,
                               first_gate_posted_bill=first_gate_posted_bill,
                               pilot_training_posted_bill=pilot_training_posted_bill)
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=saved["candidate_checkpoint_id"],
                    task_split="test", options=OPTIONS,
                    display_name=f"V16 hybrid checkpoint {stage} step{saved['candidate_step']}",
                    idempotency_key=request_key(
                        stage, f"eval/{bench_id}/{json.dumps(OPTIONS, sort_keys=True)}",
                        saved["candidate_checkpoint_id"]))
                record["eval_id"] = receipt.eval_run_id
                record["checkpoint_id"] = saved["candidate_checkpoint_id"]
                save_state(saved)
            require(record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
                    "Existing evaluation used another checkpoint")
            if record.get("eval_id") and record.get("verified_before"):
                verify_existing_eval(client, saved, stage)
            else:
                # The initial create receipt is authoritative; API run details
                # can appear a moment later. Every repeat verifies them first.
                record["verified_before"] = True
                save_state(saved)
            print(json.dumps({"eval_id": record["eval_id"],
                              "url": links.evaluation(record["eval_id"]),
                              "budget": cost}, indent=2))
            return
        raise AssertionError("Unknown command")


if __name__ == "__main__":
    main()
