"""Offline-first, cost-gated launcher for the paired v4/v12 prompt comparison.

``plan`` is local. Cloud mutation requires explicit ``diagnose``,
``diagnose-batch``, ``upload``, or ``submit``. The parent task owns those
commands for this experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import RateLimitError
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (checked_client, posted_costs, project_id,
                              source_checkpoint, verify_deployment)
from prompt_gate_v12.openings import (BREAK_BASE, OPENINGS_SHA256, POST_BASE,
                                      audit_prior_openings)
from prompt_gate_v12.packaging import runtime_digest, stage_runtime
from prompt_gate_v12.report import (CHECKPOINT_ID, MODEL, PROJECT_ID,
                                    audit_case, read_run)
from prompt_gate_v12.spec import GAME_COUNT, OPTIONS, SPEC_NAME, build_spec, task_spec
from search_guided_v1_pilot import in_flight_runs
import shot_sft_batch1_fallback as sft_fallback
from shot_sft_recovery_probe import (FUTURE_EVAL_RESERVE_USD,
                                     RETAINED_MARGIN_USD,
                                     UNSETTLED_RESERVE_USD)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-prompt-gate-v12-state.json"
REPORT = ROOT / "prompt_gate_v12_report.json"
ORG = "sf-hackathon"
FROZEN_RUNTIME_SHA256 = "e1ca96e1c8d2be19e7b378adaf5874d6aa5eab6640e1fe40a17f2d4c461966c0"
STARTING_CREDIT_USD = 1000.0  # User-reported; no verified wallet endpoint.
RESERVE_USD = (UNSETTLED_RESERVE_USD + FUTURE_EVAL_RESERVE_USD +
               RETAINED_MARGIN_USD)
WHOLE_EXPERIMENT_ALLOWANCE_USD = 60.0  # 8 diagnostics plus 200 full games.
BATCH4_RUN = sft_fallback.BATCH4_RUN
BATCH4_BILL_ALLOWANCE_USD = sft_fallback.UNPOSTED_BATCH4_RESERVE_USD
BATCH1_STATE = sft_fallback.STATE
BATCH1_BILL_ALLOWANCE_USD = sft_fallback.ALLOWANCE_USD
DIAGNOSTICS = tuple((kind, seed, seat, variant)
                    for kind, seed in (("post", POST_BASE), ("break", BREAK_BASE))
                    for seat in (0, 1) for variant in ("v4", "v12"))


class DiagnosticConcurrencyLimit(RuntimeError):
    """The provider definitively rejected a diagnostic before creating it."""


def source_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-prompt-gate-v12-") as folder:
        return runtime_digest(stage_runtime(folder))


def checked_digest() -> str:
    digest = source_digest()
    if digest != FROZEN_RUNTIME_SHA256:
        raise RuntimeError(f"Prompt gate runtime changed: {digest}")
    return digest


def plan() -> dict:
    return {
        "organization": ORG, "project_id": PROJECT_ID,
        "spec_name": SPEC_NAME, "actor_model": MODEL,
        "actor_checkpoint_id": CHECKPOINT_ID,
        "opponent_deployment_id": "dpy_03a842c9aa154fc48ab6e6334adb1896",
        "runtime_sha256": checked_digest(),
        "openings_sha256": OPENINGS_SHA256,
        "prior_physical_states_checked": audit_prior_openings(),
        "racks": 50, "post_break_racks": 25, "varied_break_racks": 25,
        "actor_seats": [0, 1], "prompt_arms": ["v4", "v12"],
        "test_games": GAME_COUNT, "managed_diagnostics": len(DIAGNOSTICS),
        "inference_options": OPTIONS,
        "budget_allowance_usd": WHOLE_EXPERIMENT_ALLOWANCE_USD,
        "reserve_usd": RESERVE_USD,
        "reserve_components_usd": {
            "other_unsettled": UNSETTLED_RESERVE_USD,
            "future_evaluations": FUTURE_EVAL_RESERVE_USD,
            "retained_margin": RETAINED_MARGIN_USD,
        },
        "additional_unposted_sft_allowances_cap_usd": (
            BATCH4_BILL_ALLOWANCE_USD + BATCH1_BILL_ALLOWANCE_USD),
        "predeclared_switch_gate": (
            "all 200 native games must replay exactly; paired 50-rack bootstrap "
            "95% lower bound for v12-minus-v4 win rate > 0; no increase in "
            "invalid actor shots or actor fouls"),
        "cloud_resource_created": False,
    }


def read_state() -> dict:
    if not STATE.exists():
        return {"runtime_sha256": checked_digest(), "diagnostics": {}}
    saved = json.loads(STATE.read_text())
    if saved.get("runtime_sha256") != checked_digest():
        raise RuntimeError("Saved prompt gate state belongs to another runtime")
    return saved


def write_state(value: dict) -> None:
    temp = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, STATE)


def key(operation: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG}/{SPEC_NAME}/{FROZEN_RUNTIME_SHA256}/{operation}"))


def budget(client) -> dict:
    posted, by_run = posted_costs(client)
    # These SFT runs can be terminal while their bills are still absent from
    # the org snapshot. Hold only the unpaid part of each committed allowance
    # so a later posted charge is not counted twice.
    batch4_posted = by_run.get(BATCH4_RUN, 0.0)
    batch4_unposted = max(0.0, BATCH4_BILL_ALLOWANCE_USD - batch4_posted)
    batch1_state = json.loads(BATCH1_STATE.read_text()) if BATCH1_STATE.exists() else {}
    batch1_run = batch1_state.get("run_id")
    if batch1_run is not None and (not isinstance(batch1_run, str) or not batch1_run):
        raise RuntimeError("Saved batch-1 SFT run ID is invalid")
    batch1_posted = by_run.get(batch1_run, 0.0) if batch1_run else 0.0
    batch1_unposted = max(0.0, BATCH1_BILL_ALLOWANCE_USD - batch1_posted) if batch1_run else 0.0
    additional_unposted = batch4_unposted + batch1_unposted
    # The generic scanner only walks spec-bound RL/eval runs. Dataset-backed
    # SFT runs are invisible there, so inspect this exact saved fallback run.
    batch1_status = sft_fallback.verify_run(client, batch1_run).status if batch1_run else None
    batch1_active = batch1_status is not None and batch1_status not in {
        "succeeded", "failed", "cancelled"}
    active = ([{"kind": "sft", "id": batch1_run, "status": batch1_status}]
              if batch1_active else in_flight_runs(client, project=PROJECT_ID))
    headroom = (STARTING_CREDIT_USD - posted - WHOLE_EXPERIMENT_ALLOWANCE_USD -
                RESERVE_USD - additional_unposted)
    allowed = headroom >= 0
    result = {
        "posted_usd": round(posted, 4),
        "whole_experiment_allowance_usd": WHOLE_EXPERIMENT_ALLOWANCE_USD,
        "reserve_usd": RESERVE_USD,
        "future_evaluation_reserve_usd": FUTURE_EVAL_RESERVE_USD,
        "batch4_posted_usd": round(batch4_posted, 4),
        "batch4_unposted_allowance_usd": round(batch4_unposted, 4),
        "batch1_run_id": batch1_run,
        "batch1_status": batch1_status,
        "batch1_posted_usd": round(batch1_posted, 4),
        "batch1_unposted_allowance_usd": round(batch1_unposted, 4),
        "additional_unposted_allowances_usd": round(additional_unposted, 4),
        "arithmetic_headroom_usd": round(headroom, 4),
        "user_reported_starting_credit_usd": STARTING_CREDIT_USD,
        "visible_inflight_runs": active,
        "passes": allowed and not active,
        "wallet_balance_verified": False,
        "provider_dollar_auto_stop": False,
    }
    if not result["passes"]:
        raise RuntimeError("Prompt A/B cost gate failed: " + json.dumps(result))
    return result


def verify_source(client) -> None:
    if project_id(client) != PROJECT_ID:
        raise RuntimeError("Wrong Trajectory project for prompt A/B")
    source_checkpoint(client, PROJECT_ID)
    verify_deployment(client, PROJECT_ID)


def diagnostic_case(index: int) -> tuple[str, int, int, str]:
    if type(index) is not int or index not in range(len(DIAGNOSTICS)):
        raise ValueError("Diagnostic index must be 0..7")
    return DIAGNOSTICS[index]


def audit_diagnostic(client, diagnostic_id: str, index: int) -> dict:
    if client.diagnostics.get_status(diagnostic_id).status != "completed":
        raise RuntimeError("Prompt gate diagnostic is incomplete")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    if report.failure or report.base_model_slug != MODEL or len(report.tasks or []) != 1:
        raise RuntimeError("Prompt gate diagnostic did not complete one Qwen game")
    item = report.tasks[0]
    if (item.status != "completed" or item.termination_reason != "ENV_DONE" or
            item.reward not in (0.0, 0.5, 1.0) or item.failure or
            not item.trajectory_id):
        raise RuntimeError("Prompt gate diagnostic lacks a native game grade")
    audited = audit_case(client, item, diagnostic_case(index))
    if audited["shots"] < 1:
        raise RuntimeError("Diagnostic did not play a physical shot")
    return audited


def require_diagnostics(client, saved: dict) -> None:
    records = saved.get("diagnostics", {})
    if set(records) != {str(index) for index in range(len(DIAGNOSTICS))}:
        raise RuntimeError("All eight native diagnostics are required before upload")
    for index in range(len(DIAGNOSTICS)):
        diagnostic_id = records[str(index)].get("id")
        if not diagnostic_id:
            raise RuntimeError("Diagnostic receipt is absent")
        audit_diagnostic(client, diagnostic_id, index)


def start_diagnostic(client, saved: dict, index: int, root: Path) -> str:
    """Persist the no-retry marker before a non-idempotent SDK submission."""
    diagnostic_case(index)
    record = saved.setdefault("diagnostics", {}).setdefault(str(index), {})
    if record.get("id"):
        return record["id"]
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt may be lost; inspect cloud before retrying")
    task = task_spec(*diagnostic_case(index)).model_copy(
        update={"runtime": DockerfileBuild("Dockerfile")})
    record["submitted"] = True
    record.pop("last_error", None)
    write_state(saved)
    try:
        receipt = start_task_diagnostic(
            client, task, agent_id=PROJECT_ID, root=root,
            base_model_slug=MODEL,
            options={name: value for name, value in OPTIONS.items()
                     if not name.startswith("val_")},
        )
    except RateLimitError as exc:
        if "concurrency_limit_exceeded" not in str(exc):
            raise
        record["submitted"] = False
        record["last_error"] = "concurrency_limit_exceeded"
        write_state(saved)
        raise DiagnosticConcurrencyLimit(
            f"Diagnostic {index} was rejected by the concurrency limit; rerun later") from exc
    record["id"] = receipt.benchmark_diagnostic_id
    write_state(saved)
    return record["id"]


def diagnose(client, saved: dict, index: int) -> str:
    verify_source(client)
    budget(client)
    with tempfile.TemporaryDirectory(prefix="pool-prompt-v12-diag-") as folder:
        root = stage_runtime(folder)
        if runtime_digest(root) != FROZEN_RUNTIME_SHA256:
            raise RuntimeError("Prompt gate runtime drifted before diagnostic")
        return start_diagnostic(client, saved, index, root)


def diagnose_batch(client, saved: dict) -> dict:
    """Submit diagnostics 1..7 after auditing 0, with one live cost gate.

    A pending diagnostic is reported as pending and audited on a later call.
    ``upload`` independently requires an exact native replay of all eight.
    """
    verify_source(client)
    initial = saved.get("diagnostics", {}).get("0", {})
    if not initial.get("id"):
        raise RuntimeError("Diagnostic 0 needs a saved receipt and native audit first")
    first_audit = audit_diagnostic(client, initial["id"], 0)
    for index in range(1, len(DIAGNOSTICS)):
        record = saved.get("diagnostics", {}).get(str(index), {})
        if record.get("submitted") and not record.get("id"):
            raise RuntimeError(
                f"Diagnostic {index} receipt may be lost; inspect cloud before retrying")
    budget_result = budget(client)
    results = {"0": {"id": initial["id"], "status": "completed",
                     "audit": first_audit}}
    with tempfile.TemporaryDirectory(prefix="pool-prompt-v12-diag-batch-") as folder:
        root = stage_runtime(folder)
        if runtime_digest(root) != FROZEN_RUNTIME_SHA256:
            raise RuntimeError("Prompt gate runtime drifted before diagnostic batch")
        for index in range(1, len(DIAGNOSTICS)):
            try:
                diagnostic_id = start_diagnostic(client, saved, index, root)
            except DiagnosticConcurrencyLimit:
                return {"budget": budget_result, "diagnostics": results,
                        "ready_for_upload": False,
                        "concurrency_limit_at_index": index}
            state = client.diagnostics.get_status(diagnostic_id).status
            if state == "completed":
                results[str(index)] = {"id": diagnostic_id, "status": state,
                                       "audit": audit_diagnostic(client,
                                                                 diagnostic_id, index)}
            elif state in ("pending", "running"):
                results[str(index)] = {"id": diagnostic_id, "status": state}
            else:
                raise RuntimeError(f"Diagnostic {index} ended with {state}: {diagnostic_id}")
    return {"budget": budget_result, "diagnostics": results,
            "ready_for_upload": all(row["status"] == "completed"
                                    for row in results.values())}


def upload(client, saved: dict, *, wait_seconds: int = 45) -> str | None:
    verify_source(client)
    require_diagnostics(client, saved)
    budget(client)
    if saved.get("bench_id"):
        return saved["bench_id"]
    with tempfile.TemporaryDirectory(prefix="pool-prompt-v12-upload-") as folder:
        root = stage_runtime(folder)
        if runtime_digest(root) != FROZEN_RUNTIME_SHA256:
            raise RuntimeError("Prompt gate runtime drifted before upload")
        operation = (get_operation(client, saved["upload_operation_id"])
                     if saved.get("upload_operation_id") else
                     start_push(client, build_spec(), agent_id=PROJECT_ID,
                                root=root, build_images=True,
                                idempotency_key=key("upload")))
        if not saved.get("upload_operation_id"):
            saved["upload_operation_id"] = operation.id
            write_state(saved)
        try:
            result = operation.result(timeout=wait_seconds)
        except TimeoutError:
            return None
        bench_id = result.status.bench_id
        if not bench_id:
            raise RuntimeError("Prompt gate upload finished without a spec ID")
        saved["bench_id"] = bench_id
        write_state(saved)
        return bench_id


def submit(client, saved: dict) -> str:
    verify_source(client)
    require_diagnostics(client, saved)
    budget(client)
    bench_id = saved.get("bench_id")
    if not bench_id or not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError("Prompt gate spec must be uploaded and ready first")
    mapping, content_hash = __import__("prompt_gate_v12.report", fromlist=["task_map"]).task_map(
        client, bench_id)
    if len(mapping) != GAME_COUNT:
        raise RuntimeError("Prompt gate spec lacks the full paired cohort")
    if saved.get("runtime_content_hash") not in (None, content_hash):
        raise RuntimeError("Prompt gate cloud runtime changed")
    saved["runtime_content_hash"] = content_hash
    write_state(saved)
    if saved.get("run_id"):
        return saved["run_id"]
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=MODEL, task_split="test",
        parent_checkpoint_id=CHECKPOINT_ID, options=OPTIONS,
        display_name="Step49 Qwen v4 vs v12 prompt A/B, 200 guarded games",
        idempotency_key=key(f"eval/{bench_id}"),
    )
    saved["run_id"] = receipt.eval_run_id
    write_state(saved)
    return receipt.eval_run_id


def report(client, saved: dict) -> dict:
    if not saved.get("bench_id") or not saved.get("run_id"):
        raise RuntimeError("A complete paired prompt evaluation is required")
    if REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite {REPORT}")
    audited = read_run(client, saved["bench_id"], saved["run_id"])
    if audited["runtime_content_hash"] != saved.get("runtime_content_hash"):
        raise RuntimeError("Audited cloud runtime differs from pinned upload")
    temp = REPORT.with_name(REPORT.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(audited, indent=2, sort_keys=True) + "\n")
    os.replace(temp, REPORT)
    saved["report_sha256"] = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    write_state(saved)
    return {"report": str(REPORT), "comparison": audited["comparison"]}


def status(client, saved: dict) -> dict:
    result = {"runtime_sha256": saved["runtime_sha256"],
              "diagnostics": {}, "upload_operation_id": saved.get("upload_operation_id"),
              "bench_id": saved.get("bench_id"), "run_id": saved.get("run_id"),
              "report_sha256": saved.get("report_sha256")}
    for index, record in saved.get("diagnostics", {}).items():
        did = record.get("id")
        result["diagnostics"][index] = {
            "id": did,
            "status": client.diagnostics.get_status(did).status if did else
                      "receipt_missing" if record.get("submitted") else "not_submitted"}
    if saved.get("bench_id"):
        result["spec_ready"] = client.specs.retrieve_readiness(saved["bench_id"]).ready
    if saved.get("run_id"):
        run = client.evals.runs.retrieve(saved["run_id"])
        progress = client.evals.runs.progress(saved["run_id"])
        result["run"] = {"status": run.status,
                         "terminal": progress.terminal_rollouts,
                         "remaining": progress.remaining_rollouts}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "diagnose",
                                            "diagnose-batch", "upload",
                                            "submit", "status", "report"))
    parser.add_argument("--diag-index", type=int)
    parser.add_argument("--wait-seconds", type=int, default=45)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return
    client = checked_client()
    saved = read_state()
    if args.command == "budget":
        value = budget(client)
    elif args.command == "diagnose":
        if args.diag_index is None:
            parser.error("diagnose requires --diag-index 0..7")
        value = {"diagnostic_id": diagnose(client, saved, args.diag_index)}
    elif args.command == "diagnose-batch":
        if args.diag_index is not None:
            parser.error("diagnose-batch always covers indexes 1..7")
        value = diagnose_batch(client, saved)
    elif args.command == "upload":
        value = {"bench_id": upload(client, saved, wait_seconds=args.wait_seconds)}
    elif args.command == "submit":
        value = {"run_id": submit(client, saved)}
    elif args.command == "report":
        value = report(client, saved)
    else:
        value = status(client, saved)
    if args.command in ("upload", "submit"):
        links = PlatformLinks.from_client(client)
        if value.get("bench_id"):
            value["spec_link"] = links.spec(PROJECT_ID, value["bench_id"])
        if value.get("run_id"):
            value["run_link"] = links.evaluation(value["run_id"])
    print(json.dumps(value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
