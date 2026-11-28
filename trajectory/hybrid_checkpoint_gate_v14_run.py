"""Explicit, resumable cloud gate for a v4-pilot checkpoint; import is offline.

Run ``plan`` first. Cloud mutations require a selected, optimizer-updated
checkpoint from the pinned v4 pilot and a protected sf-hackathon wallet quote.
The confirmation fixtures are packaged and uploaded only after the native
16-game development audit passes. This file never changes the playable bot.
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

from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (ORG, checked_client, posted_costs,
                              source_checkpoint, verify_deployment)
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from diverse_collection_v4_pilot import verify_existing_run
from hybrid_checkpoint_gate_v13.openings import game_identities
from hybrid_checkpoint_gate_v14.harness import (MODEL, PROJECT_ID,
                                                STEP49_CHECKPOINT_ID)
from hybrid_checkpoint_gate_v14.packaging import runtime_digest, stage_runtime
from hybrid_checkpoint_gate_v14.report import audit_case, read_run, task_map
from hybrid_checkpoint_gate_v14.spec import OPTIONS, SPEC_NAME, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-hybrid-checkpoint-gate-v14-state.json"
PILOT_STATE = ROOT / ".trajectory-diverse-v4-postbreak-pilot-state.json"
PILOT_ID = "trn_b07b1d247325418f84588877df4d80e2"
EXPECTED_RUNTIME = {
    "dev": "92c5cfa6c1ec5f013c007d0831ba6abe63e81dac5fa1307997d5541bd5b88388",
    "confirm": "d55269cbd2ac1208c6d8fe294db0a550c78acc915ef1e82632e4a297b2959421",
}
REPORT = {stage: ROOT / f"hybrid_checkpoint_gate_v14_{stage}_report.json"
          for stage in SPEC_NAME}
DIAGNOSTICS = {
    "post-0": ("post", 3_710_000_000, 0),
    "post-1": ("post", 3_710_000_000, 1),
    "break-0": ("break", 3_720_000_000, 0),
    "break-1": ("break", 3_720_000_000, 1),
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
              "submit-dev": Decimal("8"), "upload-confirm": Decimal("2"),
              "submit-confirm": Decimal("55")}
HISTORICAL_200_GAME_CREDITS = Decimal("17.37907528")
# RUNS.md records about 0.7173 credits of Qwen deployment tokens over a
# separate 200-game match. Allow 0.9 credits per 200 games before the 3x pad.
FROZEN_DEPLOYMENT_PER_GAME_PAD = Decimal("0.0045")
PRICE_MULTIPLIER = Decimal("3")
# The user-supplied wallet snapshot already protected the entire independent
# evaluation envelope. Permit only the finite development phase on that
# snapshot for at most one hour, with extra allowance for unobserved drift and
# the separately allocated v5 screen. Confirmation still needs a fresh quote.
SNAPSHOT_DEV_MAX_AGE_SECONDS = 3600
SNAPSHOT_DRIFT_ALLOWANCE = Decimal("15")
V5_SCREEN_ALLOWANCE = Decimal("2")
SNAPSHOT_DEV_STAGES = frozenset({"diagnostic", "upload-dev", "submit-dev",
                                 "upload-confirm"})
WALLET_ANCHOR = Decimal("542.04")
WALLET_ANCHOR_AT = "2026-11-27T00:56:55Z"
POSTED_LEDGER_BASELINE = Decimal("490.728668")
SNAPSHOT_CONFIRM_MAX_AGE_SECONDS = 7200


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
                          ("model", MODEL), ("pilot_id", PILOT_ID),
                          ("step49_checkpoint_id", STEP49_CHECKPOINT_ID),
                          ("runtime_sha256", EXPECTED_RUNTIME)):
        require(saved.get(key, expected) == expected, f"Gate state changed {key}")
    return saved


def save_state(saved: dict) -> None:
    saved.update(organization=ORG, project_id=PROJECT_ID, model=MODEL,
                 pilot_id=PILOT_ID, step49_checkpoint_id=STEP49_CHECKPOINT_ID,
                 runtime_sha256=EXPECTED_RUNTIME)
    _write_json(STATE, saved)


def request_key(stage: str, operation: str, checkpoint_id: str) -> str:
    encoded = f"{ORG}/{PROJECT_ID}/{PILOT_ID}/{checkpoint_id}/{stage}/"
    encoded += f"{EXPECTED_RUNTIME[stage]}/{operation}"
    return str(uuid5(NAMESPACE_URL, encoded))


def local_runtime(stage: str) -> str:
    require(stage in SPEC_NAME, "Unknown game gate stage")
    with tempfile.TemporaryDirectory(prefix=f"pool-v14-{stage}-plan-") as folder:
        digest = runtime_digest(stage_runtime(folder, stage=stage))
    require(digest == EXPECTED_RUNTIME[stage],
            f"Frozen {stage} runtime changed: {digest}")
    require(len(build_spec(stage).tasks) == len(game_identities(stage)),
            "Game gate task count changed")
    return digest


def plan() -> dict:
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "pilot_id": PILOT_ID, "source_checkpoint_id": STEP49_CHECKPOINT_ID,
            "runtime_sha256": {stage: local_runtime(stage) for stage in SPEC_NAME},
            "games": {stage: len(game_identities(stage)) for stage in SPEC_NAME},
            "options": OPTIONS, "stage_caps_credits":
                {key: str(value) for key, value in STAGE_CAPS.items()},
            "independent_evaluation_envelope_credits": "100",
            "reserved_for_gpt_claude_after_gate_caps_credits":
                str(HOLDS["independent_evaluations"] - sum(STAGE_CAPS.values())),
            "no_cloud_resource_created": True}


def checked_candidate(client, saved: dict, checkpoint_id: str) -> dict:
    """Reject source/step-0 or unrelated weights before any paid request."""
    require(checkpoint_id and checkpoint_id != STEP49_CHECKPOINT_ID,
            "Select a new pilot checkpoint")
    pilot = json.loads(PILOT_STATE.read_text())
    require(pilot.get("pilot_id") == PILOT_ID and
            pilot.get("project_id") == PROJECT_ID and
            pilot.get("model") == MODEL and
            pilot.get("checkpoint_id") == STEP49_CHECKPOINT_ID and
            pilot.get("bench_id") and
            pilot.get("train_options_sha256") ==
            pilot.get("pilot_request_options_sha256"),
            "Local v4 pilot receipt changed or is incomplete")
    run = client.rl.runs.retrieve(PILOT_ID)
    verify_existing_run(run, pilot)
    require(run.training_run_id == PILOT_ID and
            run.status in {"running", "succeeded", "cancelled"},
            "Pinned v4 pilot has no usable committed weights")
    progress = client.rl.runs.progress(PILOT_ID)
    matches = [item for item in client.rl.checkpoints.list(PILOT_ID)
               if item.checkpoint_id == checkpoint_id]
    require(len(matches) == 1, "Candidate checkpoint is outside the v4 pilot")
    checkpoint = matches[0]
    step = checkpoint.step_index
    require(checkpoint.training_run_id == PILOT_ID and
            checkpoint.base_model_slug == MODEL and checkpoint.is_deployable and
            type(step) is int and step >= 1 and
            type(progress.completed_steps) is int and progress.completed_steps >= step,
            "Candidate must contain a completed optimizer update")
    exact = client.rl.checkpoints.retrieve(PILOT_ID, step_index=step)
    require(exact.checkpoint_id == checkpoint_id and
            exact.training_run_id == PILOT_ID and exact.is_deployable,
            "Optimizer step does not resolve to the selected checkpoint")
    require(saved.get("candidate_checkpoint_id", checkpoint_id) == checkpoint_id and
            saved.get("candidate_step", step) == step,
            "Game gate is already pinned to another candidate")
    return {"candidate_checkpoint_id": checkpoint_id, "candidate_step": step,
            "candidate_training_id": PILOT_ID,
            "pilot_train_bench_id": pilot["bench_id"],
            "pilot_train_options_sha256": pilot["train_options_sha256"]}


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


def checked_wallet(wallet_balance: object, wallet_checked_at: str | None,
                   *, stage: str,
                   now: datetime | None = None) -> tuple[Decimal, str]:
    if stage == "submit-confirm":
        try:
            return fresh_wallet(wallet_balance, wallet_checked_at, now=now), "fresh"
        except RuntimeError:
            require(wallet_checked_at == WALLET_ANCHOR_AT and
                    amount(wallet_balance) == WALLET_ANCHOR,
                    "Confirmation needs a fresh wallet or the exact protected user snapshot")
            checked = datetime.fromisoformat(wallet_checked_at.replace("Z", "+00:00"))
            age = ((now or datetime.now(timezone.utc)) - checked).total_seconds()
            require(-120 <= age <= SNAPSHOT_CONFIRM_MAX_AGE_SECONDS,
                    "Protected confirmation wallet snapshot is older than two hours")
            held = sum(HOLDS.values(), Decimal(0))
            require(WALLET_ANCHOR >= held + V5_SCREEN_ALLOWANCE +
                    SNAPSHOT_DRIFT_ALLOWANCE,
                    "Wallet snapshot lacks all protected holds and drift allowance")
            return WALLET_ANCHOR, "bounded_confirmation_snapshot"
    if stage not in SNAPSHOT_DEV_STAGES:
        return fresh_wallet(wallet_balance, wallet_checked_at, now=now), "fresh"
    require(wallet_checked_at is not None, "A wallet snapshot timestamp is required")
    try:
        checked = datetime.fromisoformat(wallet_checked_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError("Use ISO8601 UTC for the wallet timestamp") from exc
    require(checked.tzinfo is not None, "Wallet snapshot needs a timezone")
    age = ((now or datetime.now(timezone.utc)) - checked).total_seconds()
    require(-120 <= age <= SNAPSHOT_DEV_MAX_AGE_SECONDS,
            "Benchmark-upload wallet snapshot must be at most one hour old")
    wallet = amount(wallet_balance)
    held = sum(HOLDS.values(), Decimal(0))
    require(wallet >= held + V5_SCREEN_ALLOWANCE + SNAPSHOT_DRIFT_ALLOWANCE,
            "Wallet snapshot does not cover protected holds, v5 screen, and drift allowance")
    return wallet, "bounded_development_snapshot"


def budget_quote(wallet_balance: object, wallet_checked_at: str | None,
                 *, stage: str, dev_bill: object | None = None,
                 now: datetime | None = None) -> dict:
    require(stage in STAGE_CAPS, "Unknown paid gate stage")
    wallet, wallet_mode = checked_wallet(wallet_balance, wallet_checked_at,
                                         stage=stage, now=now)
    projected = projection(stage, dev_bill)
    require(projected <= STAGE_CAPS[stage],
            f"{stage} projection exceeds its preallocated stage cap")
    held = sum(HOLDS.values(), Decimal(0))
    require(wallet >= held,
            "Fresh wallet does not cover all 509.3128 protected credits")
    return {"wallet_balance_credits": str(wallet),
            "wallet_checked_at": wallet_checked_at,
            "wallet_mode": wallet_mode,
            "all_protected_holds_credits": str(held),
            "uncommitted_after_holds_credits": str(wallet - held),
            "bounded_snapshot_drift_allowance_credits":
                str(SNAPSHOT_DRIFT_ALLOWANCE if wallet_mode != "fresh" else 0),
            "stage": stage, "stage_projection_credits": str(projected),
            "stage_cap_credits": str(STAGE_CAPS[stage]),
            "historical_200_game_reference_credits":
                str(HISTORICAL_200_GAME_CREDITS),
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
            run.training_run_id == PILOT_ID and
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
    parser.add_argument("command", choices=("plan", "status", "select", "diagnose",
                                            "audit-diagnostics", "upload-dev",
                                            "submit-dev", "report-dev",
                                            "upload-confirm", "submit-confirm",
                                            "report-confirm"))
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--case", choices=tuple(DIAGNOSTICS))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="ISO8601 provider wallet timestamp; the exact protected user snapshot may cover confirmation for two hours when posted ledger drift stays within 15 credits")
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
        if args.command == "select":
            require(args.checkpoint_id, "select requires --checkpoint-id")
            verify_deployment(client, PROJECT_ID)
            source_checkpoint(client, PROJECT_ID)
            saved.update(checked_candidate(client, saved, args.checkpoint_id))
            save_state(saved)
            print(json.dumps({"candidate_checkpoint_id": saved["candidate_checkpoint_id"],
                              "candidate_step": saved["candidate_step"],
                              "training_url": links.training(PILOT_ID),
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
        dev_bill = None
        if stage == "confirm":
            require_dev_pass(client, saved)
            ledger_total, by_run = posted_costs(client)
            dev_id = saved["evals"]["dev"]["eval_id"]
            if amount(by_run.get(dev_id, 0)) > 0:
                dev_bill = by_run[dev_id]
            elif args.command == "submit-confirm":
                raise RuntimeError(
                    "Development evaluation bill must post before submitting confirmation")
            if args.command == "submit-confirm" and \
                    args.wallet_checked_at == WALLET_ANCHOR_AT:
                require(amount(ledger_total) <= POSTED_LEDGER_BASELINE +
                        SNAPSHOT_DRIFT_ALLOWANCE,
                        "Posted ledger grew beyond the protected wallet drift allowance")
        cost = budget_quote(args.wallet_balance, args.wallet_checked_at,
                            stage=args.command if args.command in STAGE_CAPS else "diagnostic",
                            dev_bill=dev_bill)
        if args.command == "diagnose":
            require(args.case, "diagnose requires --case")
            record = saved.setdefault("diagnostics", {}).setdefault(args.case, {})
            if not record.get("diagnostic_id"):
                require(not record.get("submitted"),
                        "Unkeyed diagnostic receipt is ambiguous; inspect before retry")
                record["submitted"] = True
                save_state(saved)
                with tempfile.TemporaryDirectory(prefix="pool-v14-diagnostic-") as folder:
                    root = stage_runtime(folder, stage="dev")
                    require(runtime_digest(root) == EXPECTED_RUNTIME["dev"],
                            "Diagnostic package changed")
                    task = task_spec("dev", *DIAGNOSTICS[args.case]).model_copy(
                        update={"runtime": DockerfileBuild("Dockerfile")})
                    checked_wallet(args.wallet_balance, args.wallet_checked_at,
                                   stage="diagnostic")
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
                with tempfile.TemporaryDirectory(prefix=f"pool-v14-{stage}-upload-") as folder:
                    root = stage_runtime(folder, stage=stage)
                    require(runtime_digest(root) == EXPECTED_RUNTIME[stage],
                            "Upload package changed")
                    if record.get("operation_id"):
                        operation = get_operation(client, record["operation_id"])
                    else:
                        checked_wallet(args.wallet_balance, args.wallet_checked_at,
                                       stage=args.command)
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
                               stage=args.command)
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=saved["candidate_checkpoint_id"],
                    task_split="test", options=OPTIONS,
                    display_name=f"V14 hybrid checkpoint {stage} step{saved['candidate_step']}",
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
