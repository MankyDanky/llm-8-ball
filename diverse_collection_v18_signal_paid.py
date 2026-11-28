"""Guarded future Trajectory submitter for the decisive v18 fixed-prompt screen.

No paid command can pass while hard nominations or the v17 live protocol are
provisional. Every cloud mutation additionally requires --paid, a fresh wallet,
a reconciled bill, and the separate five-credit ledger hold. Import is offline.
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
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import DockerfileBuild, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import ORG, checked_client, source_checkpoint
from diverse_collection_v3_pilot import PROJECT_ID
from diverse_collection_v18_signal.manifest import (EXPECTED_MANIFEST_SHA256,
                                                    rows_for)
from diverse_collection_v18_signal.packaging import runtime_digest, stage_runtime
from diverse_collection_v18_signal.report import replay_native_record
from diverse_collection_v18_signal.spec import (build_spec, evaluation_options,
                                                evaluation_selection,
                                                require_submission_ready)
from diverse_collection_v18_signal_screen import (_read as read_offline_state,
                                                  budget_preflight, ingest,
                                                  report as offline_report)
from hybrid_continuation_gate_v16_run import (
    RECONCILED_WALLET_FLOOR, read_state as read_v16_state,
    reconciled_pilot_bill,
)
from hybrid_live_protocol_gate_v17.harness import (
    CANDIDATE_CHECKPOINT_ID, MODEL, STEP49_CHECKPOINT_ID,
)
from trajectory_wallet_snapshot_v18 import checked_wallet as checked_protected_wallet


ROOT = Path(__file__).resolve().parent
MODE = "full1608"
SCREEN_HOLD = Decimal("5")
MINING_HOLD = Decimal("4")
HOLD_RECORD = ROOT / "v18_screen_budget_hold.json"
LEDGER = ROOT / "CREDIT_BUDGET_2026_11_27.md"
DIAGNOSTIC_CASES = (("v6", "break"), ("v6", "broad_open"),
                    ("v6", "bih_solids"), ("v1", "safety"))
REPORT_FETCH_WORKERS = 8
REPORT_FSYNC_BATCH = 32


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _profile_checkpoint(profile: str) -> str:
    if profile == "pilot-v14-4096":
        return CANDIDATE_CHECKPOINT_ID
    if profile == "step49-league-v4-4096":
        return STEP49_CHECKPOINT_ID
    raise ValueError("Unchosen or unsupported live protocol")


def _state_path(profile: str) -> Path:
    _profile_checkpoint(profile)
    return ROOT / f".trajectory-v18-full1608-{profile}-paid-state.json"


def _export_path(profile: str) -> Path:
    _profile_checkpoint(profile)
    return ROOT / f".trajectory-v18-full1608-{profile}-native.jsonl"


def _runtime_sha() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v18-paid-identity-") as folder:
        return runtime_digest(stage_runtime(folder))


def identity(profile: str) -> dict:
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "mode": MODE, "profile": profile,
            "checkpoint_id": _profile_checkpoint(profile),
            "spec_name": build_spec(MODE, profile).name,
            "manifest_sha256": EXPECTED_MANIFEST_SHA256,
            "runtime_sha256": _runtime_sha()}


def _read(profile: str) -> dict:
    expected = identity(profile)
    path = _state_path(profile)
    saved = json.loads(path.read_text()) if path.exists() else {}
    for key, value in expected.items():
        _check(saved.get(key, value) == value,
               f"Paid screen receipt differs in {key}")
    return {**expected, **saved}


def _write(profile: str, saved: dict) -> None:
    path = _state_path(profile)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


@contextmanager
def _lock(profile: str):
    with _state_path(profile).with_suffix(".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _export_lock(profile: str):
    path = _export_path(profile)
    with path.with_name(path.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _request_key(profile: str, operation: str) -> str:
    info = identity(profile)
    encoded = "/".join((ORG, info["spec_name"], info["runtime_sha256"],
                        info["checkpoint_id"], operation))
    return str(uuid5(NAMESPACE_URL, encoded))


def eval_create_request(profile: str, bench_id: str) -> dict:
    """The only create request used by submit; all 201 task splits are explicit."""
    selection = evaluation_selection(MODE)
    _check(selection == {"task_split": "all", "expected_task_count": 201,
                         "expected_native_rollouts": 1608,
                         "required_repeats_per_task": 8},
           "V18 all-task eight-repeat contract changed")
    return {
        "bench_id": bench_id, "base_model_slug": MODEL,
        "parent_checkpoint_id": _profile_checkpoint(profile),
        "task_split": selection["task_split"],
        "options": evaluation_options(MODE),
        "display_name": f"V18 fixed-prompt 201x8 signal {profile}",
        "idempotency_key": _request_key(profile, f"sample/{bench_id}"),
    }


def _hold_record() -> dict:
    """A separate, reviewable ledger amendment must exist before any mutation."""
    _check(HOLD_RECORD.is_file(),
           "Missing v18 five-credit budget hold record; amend ledger first")
    hold = json.loads(HOLD_RECORD.read_text())
    _check(hold.get("screen") == "v18-full1608" and
           hold.get("hold_credits") == "5" and
           hold.get("mining_hold_credits") == "4" and
           hold.get("combined_forward_floor_credits") == str(
               RECONCILED_WALLET_FLOOR + MINING_HOLD + SCREEN_HOLD) and
           hold.get("ledger_sha256") == _sha(LEDGER.read_bytes()),
           "V18 screen and mining holds do not match the current budget ledger")
    return hold


def paid_preflight(client, profile: str, wallet: str | None,
                   wallet_at_utc: str | None) -> dict:
    require_submission_ready(MODE, profile)
    budget_preflight(MODE, diagnostic_shots=len(DIAGNOSTIC_CASES))
    hold = _hold_record()
    first_gate_bill, pilot_bill = reconciled_pilot_bill(client, read_v16_state())
    floor = RECONCILED_WALLET_FLOOR + MINING_HOLD + SCREEN_HOLD
    balance, wallet_mode, ledger_drift = checked_protected_wallet(
        client, wallet, wallet_at_utc, first_gate_posted_bill=first_gate_bill,
        pilot_training_posted_bill=pilot_bill, protected_floor=floor)
    _check(balance >= floor,
           f"Wallet {balance} does not cover protected {floor} credits")
    if profile == "step49-league-v4-4096":
        source_checkpoint(client, PROJECT_ID)
    else:
        from hybrid_checkpoint_gate_v14_run import checked_candidate

        checked_candidate(client, {}, CANDIDATE_CHECKPOINT_ID)
    return {"fresh_wallet_credits": str(balance),
            "wallet_checked_at_utc": wallet_at_utc,
            "wallet_mode": wallet_mode,
            "snapshot_posted_ledger_drift_credits": str(ledger_drift),
            "protected_floor_plus_new_hold_credits": str(floor),
            "parallel_mining_hold_credits": str(MINING_HOLD),
            "decisive_screen_hold_credits": str(SCREEN_HOLD),
            "v18_hold_record": hold,
            "first_gate_posted_bill_credits": str(first_gate_bill),
            "pilot_posted_bill_credits": str(pilot_bill),
            "provider_dollar_autostop": False}


def _diagnostic_tasks(profile: str) -> dict[str, object]:
    spec = build_spec(MODE, profile)
    selected = {}
    for source, scenario in DIAGNOSTIC_CASES:
        row = next(row for row in rows_for(MODE)
                   if row["split"] == "train" and row["source"] == source
                   and row["scenario"] == scenario)
        task = next(task for task in spec.tasks if task.name.endswith(
            f"-{row['split']}-{source}-{row['source_task_id']:06d}"))
        selected[f"{source}/{scenario}"] = task
    return selected


def _native_record(item, detail, task_name: str, task: dict) -> dict:
    _check(detail.trajectory_id == item.trajectory_id and
           len(detail.steps or []) == 1 and not detail.steps[0].has_error,
           "Native trajectory lacks one successful step")
    messages = detail.steps[0].messages or []
    components = detail.reward_components or []
    _check(len(components) == 1 and components[0].name ==
           "v18_exact_live_fixed_prompt_hybrid" and
           components[0].explanation is not None,
           "Native trajectory lacks one pinned reward component")
    return {"trajectory_id": item.trajectory_id, "task_name": task_name,
            "task": task, "status": item.status,
            "termination_reason": item.termination_reason,
            "messages": [{"role": msg.role, "content": msg.content}
                         for msg in messages],
            "reward_name": components[0].name,
            "reward_value": components[0].value,
            "reward_explanation": components[0].explanation}


def _diagnostic_audit(client, profile: str, key: str, diagnostic_id: str) -> dict:
    _check(client.diagnostics.get_status(diagnostic_id).status == "completed",
           "Pinned diagnostic is unfinished")
    diag = client.diagnostics.get_diagnostics(diagnostic_id)
    _check(diag.benchmark_diagnostic_id == diagnostic_id and
           diag.status == "completed" and not diag.failure and
           diag.base_model_slug == MODEL and len(diag.tasks or []) == 1,
           "Diagnostic failed or used a different model")
    task_spec = _diagnostic_tasks(profile)[key]
    row = next(row for row in rows_for(MODE)
               if task_spec.name.endswith(
                   f"-{row['split']}-{row['source']}-{row['source_task_id']:06d}"))
    task = {"mode": MODE, "profile": profile, "split": row["split"],
            "source": row["source"], "source_task_id": row["source_task_id"]}
    item = diag.tasks[0]
    detail = client.trajectories.retrieve(item.trajectory_id,
                                          include_steps=True,
                                          include_reward_components=True)
    record = _native_record(item, detail, task_spec.name, task)
    replayed = replay_native_record(record)
    _check(math.isclose(float(item.reward), replayed["reward"], abs_tol=1e-6),
           "Diagnostic reward differs from physical replay")
    return {"diagnostic_id": diagnostic_id, "trajectory_id": item.trajectory_id,
            "scenario": row["scenario"], "schema_valid": replayed["schema_valid"],
            "reward": replayed["reward"]}


def verify_spec(client, profile: str, bench_id: str) -> tuple[dict[str, dict], str]:
    local = build_spec(MODE, profile)
    cloud = client.specs.retrieve(bench_id)
    _check(cloud.agent_id == PROJECT_ID and cloud.name == local.name and
           cloud.description == local.description and
           client.specs.retrieve_readiness(bench_id).ready,
           "Uploaded v18 spec differs or is not ready")
    expected = {(task.split, task.name): task for task in local.tasks}
    map_by_id = {}
    runtime_ids = set()
    seen = set()
    for item in client.specs.tasks.list(bench_id):
        key = (item.split, item.label)
        task = expected.get(key)
        _check(task is not None and key not in seen and item.task_id and
               item.task_id not in map_by_id and item.runtime_id and
               item.build_status == "ready" and
               item.run_command == task.run_command and
               {tag.label for tag in item.task_categories or []} == set(task.tags),
               "Uploaded v18 task differs from pinned local spec")
        seen.add(key)
        runtime_ids.add(item.runtime_id)
        row = next(row for row in rows_for(MODE)
                   if task.name.endswith(
                       f"-{row['split']}-{row['source']}-{row['source_task_id']:06d}"))
        map_by_id[item.task_id] = {
            "task_name": task.name,
            "task": {"mode": MODE, "profile": profile, "split": row["split"],
                     "source": row["source"],
                     "source_task_id": row["source_task_id"]},
        }
    _check(seen == set(expected) and len(map_by_id) == 201 and
           len(runtime_ids) == 1,
           "Uploaded v18 spec lacks exactly 201 pinned tasks")
    runtimes = [runtime for runtime in client.specs.runtimes.list(bench_id)
                if runtime.runtime_id in runtime_ids]
    _check(len(runtimes) == 1 and bool(runtimes[0].content_hash),
           "Uploaded v18 spec has no single content-hashed runtime")
    return map_by_id, runtimes[0].content_hash


def _verify_eval_request(run, profile: str, bench_id: str) -> None:
    """Check the exact paid request even before all rollouts finish."""
    selection = evaluation_selection(MODE)
    options = evaluation_options(MODE)
    choice = run.task_selection
    _check(run.agent_id == PROJECT_ID and
           run.bench_id == bench_id and run.base_model_slug == MODEL and
           run.parent_checkpoint_id == _profile_checkpoint(profile) and
           run.total_rollouts == selection["expected_native_rollouts"] and
           choice is not None and choice.split == "all" and
           choice.selected_task_count == selection["expected_task_count"] and
           run.options is not None and
           all(getattr(run.options, key, None) == value
               for key, value in options.items()),
           "Evaluation did not sample all 201 tasks eight times")


def verify_eval(client, profile: str, bench_id: str,
                eval_id: str) -> tuple[dict[str, dict], dict[str, object]]:
    mapping, _ = verify_spec(client, profile, bench_id)
    run = client.evals.runs.retrieve(eval_id)
    _verify_eval_request(run, profile, bench_id)
    _check(run.status == "completed", "V18 evaluation is not completed")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    _check(progress.total_rollouts == 1608 and
           progress.terminal_rollouts == 1608 and
           progress.remaining_rollouts == 0 and live is not None and
           live.scored_rollouts == 1608 and
           all(getattr(live, key, None) == 0 for key in
               ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts")),
           "V18 eval has missing, failed, or unfinished native rollouts")
    items = list(client.trajectories.list(eval_run_id=eval_id))
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id))
    reward_by_id = {item.trajectory_id: item for item in rewards}
    verify_native_task_counts(items, mapping)
    _check(len(rewards) == len(reward_by_id) == 1608 and
           set(reward_by_id) == {item.trajectory_id for item in items},
           "Native eval reward roster differs from all 1,608 trajectories")
    return mapping, {"items": items, "reward_by_id": reward_by_id}


def verify_native_task_counts(items: list, mapping: dict[str, dict]) -> None:
    counts = Counter(item.task_id for item in items)
    ids = [item.trajectory_id for item in items]
    _check(len(mapping) == 201 and len(items) == len(set(ids)) == 1608 and
           set(counts) == set(mapping) and all(count == 8 for count in counts.values()),
           "Native eval lacks eight distinct trajectories per all 201 tasks")


def _paid_client(profile: str, wallet: str | None,
                 wallet_at_utc: str | None) -> tuple[object, dict]:
    require_submission_ready(MODE, profile)
    client = checked_client()
    return client, paid_preflight(client, profile, wallet, wallet_at_utc)


def diagnose(profile: str, wallet: str | None,
             wallet_at_utc: str | None) -> dict:
    client, budget = _paid_client(profile, wallet, wallet_at_utc)
    results = {}
    for key, task in _diagnostic_tasks(profile).items():
        with _lock(profile):
            saved = _read(profile)
            existing = saved.get("diagnostics", {}).get(key)
            if existing and existing.get("diagnostic_id"):
                diagnostic_id = existing["diagnostic_id"]
                if client.diagnostics.get_status(diagnostic_id).status == "completed":
                    results[key] = _diagnostic_audit(client, profile, key,
                                                     diagnostic_id)
                else:
                    results[key] = {"diagnostic_id": diagnostic_id,
                                    "status": "pending"}
                continue
            _check(not existing or not existing.get("submitted"),
                   f"Ambiguous {key} diagnostic submission; inspect provider")
            saved.setdefault("diagnostics", {})[key] = {"submitted": True}
            _write(profile, saved)
        with tempfile.TemporaryDirectory(prefix="pool-v18-diagnostic-") as folder:
            root = stage_runtime(folder)
            _check(runtime_digest(root) == saved["runtime_sha256"],
                   "V18 runtime changed before diagnostic")
            task = task.model_copy(update={"runtime": DockerfileBuild("Dockerfile")})
            receipt = start_task_diagnostic(
                client, task, agent_id=PROJECT_ID, root=root,
                base_model_slug=MODEL,
                options={key: value for key, value in evaluation_options(MODE).items()
                         if not key.startswith("val_")},
            )
        with _lock(profile):
            saved = _read(profile)
            _check(saved["diagnostics"][key] == {"submitted": True},
                   "Diagnostic claim changed during submission")
            saved["diagnostics"][key]["diagnostic_id"] = receipt.benchmark_diagnostic_id
            saved["budget_quote"] = budget
            _write(profile, saved)
        results[key] = {"diagnostic_id": receipt.benchmark_diagnostic_id,
                        "submitted": True}
    return results


def audit_diagnostics(client, profile: str, saved: dict) -> dict:
    diagnostics = saved.get("diagnostics", {})
    _check(set(diagnostics) == set(_diagnostic_tasks(profile)) and
           all(value.get("diagnostic_id") for value in diagnostics.values()),
           "All four pinned diagnostics must exist")
    return {key: _diagnostic_audit(client, profile, key, value["diagnostic_id"])
            for key, value in diagnostics.items()}


def upload(profile: str, wallet: str | None,
           wallet_at_utc: str | None) -> dict:
    client, budget = _paid_client(profile, wallet, wallet_at_utc)
    saved = _read(profile)
    audit_diagnostics(client, profile, saved)
    if saved.get("bench_id"):
        mapping, cloud_hash = verify_spec(client, profile, saved["bench_id"])
        _check(cloud_hash == saved.get("cloud_runtime_content_hash"),
               "Uploaded v18 runtime changed")
        return {"bench_id": saved["bench_id"], "existing": True,
                "tasks": len(mapping)}
    with tempfile.TemporaryDirectory(prefix="pool-v18-upload-") as folder:
        root = stage_runtime(folder)
        _check(runtime_digest(root) == saved["runtime_sha256"],
               "V18 runtime changed before upload")
        operation = start_push(
            client, build_spec(MODE, profile), agent_id=PROJECT_ID, root=root,
            build_images=True,
            idempotency_key=_request_key(profile, "upload"),
        )
        result = operation.result(timeout=45 * 60)
        bench_id = result.status.bench_id
        _check(bool(bench_id), "V18 upload returned no spec ID")
    mapping, cloud_hash = verify_spec(client, profile, bench_id)
    with _lock(profile):
        saved = _read(profile)
        _check(not saved.get("bench_id"), "Concurrent v18 upload changed receipt")
        saved.update(bench_id=bench_id, cloud_runtime_content_hash=cloud_hash,
                     budget_quote=budget)
        _write(profile, saved)
    return {"bench_id": bench_id, "tasks": len(mapping),
            "url": PlatformLinks(ORG).spec(PROJECT_ID, bench_id)}


def submit(profile: str, wallet: str | None,
           wallet_at_utc: str | None) -> dict:
    client, budget = _paid_client(profile, wallet, wallet_at_utc)
    saved = _read(profile)
    audit_diagnostics(client, profile, saved)
    _check(bool(saved.get("bench_id")), "Upload exact 201-task spec first")
    mapping, cloud_hash = verify_spec(client, profile, saved["bench_id"])
    _check(len(mapping) == 201 and cloud_hash == saved.get("cloud_runtime_content_hash"),
           "Cloud spec content hash differs from pinned upload")
    if saved.get("eval_id"):
        return {"eval_id": saved["eval_id"], "existing": True}
    _check(not saved.get("eval_submitted"),
           "Ambiguous v18 eval submission; inspect provider before retry")
    request = eval_create_request(profile, saved["bench_id"])
    with _lock(profile):
        saved = _read(profile)
        _check(not saved.get("eval_submitted"), "Concurrent v18 submit claim")
        saved["eval_submitted"] = True
        _write(profile, saved)
    receipt = client.evals.create(**request)
    with _lock(profile):
        saved = _read(profile)
        _check(saved.get("eval_submitted") and not saved.get("eval_id"),
               "V18 eval receipt changed during submission")
        saved.update(eval_id=receipt.eval_run_id, budget_quote=budget)
        _write(profile, saved)
    return {"eval_id": receipt.eval_run_id,
            "url": PlatformLinks(ORG).evaluation(receipt.eval_run_id),
            "task_split": "all", "expected_native_rollouts": 1608,
            "budget": budget}


def status(profile: str) -> dict:
    saved = _read(profile)
    client = checked_client()
    result = {"bench_id": saved.get("bench_id"),
              "eval_id": saved.get("eval_id"),
              "diagnostics": saved.get("diagnostics", {})}
    if saved.get("eval_id"):
        progress = client.evals.runs.progress(saved["eval_id"])
        result["evaluation"] = {"status": progress.status,
                                "terminal": progress.terminal_rollouts,
                                "remaining": progress.remaining_rollouts,
                                "total": progress.total_rollouts}
    return result


def _export_and_replay(client, profile: str, mapping: dict[str, dict],
                       items: list) -> tuple[Path, dict, int]:
    """Append only missing native IDs, then strictly audit each record once."""
    export = _export_path(profile)
    prior = {}
    if export.exists():
        for line in export.read_text().splitlines():
            record = json.loads(line)
            tid = record["trajectory_id"]
            _check(tid not in prior, "Duplicate native export trajectory")
            prior[tid] = record
    expected_ids = {item.trajectory_id for item in items}
    _check(set(prior) <= expected_ids, "Export contains another evaluation")
    pending = sorted((item for item in items
                      if item.trajectory_id not in prior),
                     key=lambda item: (item.task_id, item.trajectory_id))

    def fetch_native(item):
        identity = mapping[item.task_id]
        detail = client.trajectories.retrieve(
            item.trajectory_id, include_steps=True,
            include_reward_components=True)
        return _native_record(item, detail, identity["task_name"], identity["task"])

    with export.open("a") as handle:
        with ThreadPoolExecutor(max_workers=REPORT_FETCH_WORKERS) as pool:
            for count, record in enumerate(pool.map(fetch_native, pending), 1):
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                if count % REPORT_FSYNC_BATCH == 0:
                    handle.flush()
                    os.fsync(handle.fileno())
        handle.flush()
        os.fsync(handle.fileno())
    ingest(export, MODE, profile)
    audited_rows = read_offline_state(MODE, profile)["rows"]
    _check(set(audited_rows) == expected_ids,
           "Strict offline audit differs from provider trajectory identities")
    return export, audited_rows, len(pending)


def progressive_report(profile: str) -> dict:
    """Read-only, provisional native audit while the fixed eval is running."""
    saved = _read(profile)
    _check(saved.get("bench_id") and saved.get("eval_id"),
           "No decisive v18 evaluation receipt")
    client = checked_client()
    mapping, _ = verify_spec(client, profile, saved["bench_id"])
    run = client.evals.runs.retrieve(saved["eval_id"])
    _verify_eval_request(run, profile, saved["bench_id"])
    progress = client.evals.runs.progress(saved["eval_id"])
    _check(progress.total_rollouts == 1608 and
           0 <= progress.terminal_rollouts <= 1608 and
           0 <= progress.remaining_rollouts <= 1608,
           "Progressive eval progress differs from 1,608-shot request")
    roster = list(client.trajectories.list(eval_run_id=saved["eval_id"]))
    counts = Counter(item.task_id for item in roster)
    ids = [item.trajectory_id for item in roster]
    _check(len(roster) <= 1608 and len(ids) == len(set(ids)) and
           set(counts) <= set(mapping) and all(count <= 8 for count in counts.values()),
           "Progressive provider roster exceeds fixed 201x8 task request")
    successful = [item for item in roster
                  if item.status == "completed" and
                  item.termination_reason == "ENV_DONE" and
                  item.reward is not None]
    _check(all(math.isfinite(float(item.reward)) for item in successful),
           "Completed native item has nonfinite reward")
    with _export_lock(profile):
        export, audited_rows, fetched = _export_and_replay(
            client, profile, mapping, successful)
    for item in successful:
        _check(math.isclose(float(item.reward),
                            audited_rows[item.trajectory_id]["reward"], abs_tol=1e-6),
               "Progressive native item reward differs from verified formula")
    mismatched = sorted(tid for tid, row in audited_rows.items()
                        if row["local_continuation_divergence"])
    groups = Counter((row["split"], row["source"], row["source_task_id"])
                     for row in audited_rows.values())
    return {"bench_id": saved["bench_id"], "eval_id": saved["eval_id"],
            "profile": profile, "mode": MODE, "run_status": run.status,
            "provider_terminal_rollouts": progress.terminal_rollouts,
            "provider_remaining_rollouts": progress.remaining_rollouts,
            "provider_listed_trajectories": len(roster),
            "provider_completed_scored_trajectories": len(successful),
            "provider_not_yet_auditable": len(roster) - len(successful),
            "newly_exported": fetched,
            "strictly_audited_native_rows": len(audited_rows),
            "complete_eight_sample_groups": sum(count == 8 for count in groups.values()),
            "native_reward_arithmetic_verified": len(audited_rows),
            "normalized_first_event_tactical_verified": len(audited_rows),
            "local_continuation_mismatch_count": len(mismatched),
            "local_continuation_mismatch_trajectory_ids": mismatched,
            "native_export": str(export), "provisional_only": True,
            "full_1608_report_required_for_signal_gate": True}


def report(profile: str) -> dict:
    saved = _read(profile)
    _check(saved.get("bench_id") and saved.get("eval_id"),
           "No decisive v18 evaluation receipt")
    client = checked_client()
    mapping, native = verify_eval(client, profile, saved["bench_id"], saved["eval_id"])
    with _export_lock(profile):
        export, audited_rows, _ = _export_and_replay(
            client, profile, mapping, native["items"])
    # Ingest performs the single strict physical/native arithmetic replay for
    # every exported row. Compare that audited state against the provider's
    # separate item and reward rosters without repeating 1,608 continuations.
    expected_ids = {item.trajectory_id for item in native["items"]}
    _check(set(audited_rows) == expected_ids,
           "Strict offline audit lacks all provider trajectory identities")
    for item in native["items"]:
        reward = native["reward_by_id"][item.trajectory_id]
        audited_reward = audited_rows[item.trajectory_id]["reward"]
        _check(reward.task_id == item.task_id and
               math.isclose(float(reward.reward), audited_reward, abs_tol=1e-6) and
               math.isclose(float(item.reward), audited_reward, abs_tol=1e-6),
               "Native eval reward differs from verified native formula")
    audited = offline_report(MODE, profile)
    _check(audited["summary"]["native_rollouts"] == 1608 and
           audited["summary"]["prompt_groups"] == 201,
           "Strict v18 report lacks all native groups")
    return {"bench_id": saved["bench_id"], "eval_id": saved["eval_id"],
            "native_export": str(export), **audited}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "diagnose", "diagnostic-report",
                                            "upload", "submit", "status",
                                            "progressive-report", "report"))
    parser.add_argument("--profile", choices=("pilot-v14-4096",
                                             "step49-league-v4-4096"), required=True)
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--wallet-credits")
    parser.add_argument("--wallet-at-utc")
    args = parser.parse_args()
    if args.command == "plan":
        from diverse_collection_v18_signal_screen import plan

        result = plan(MODE, args.profile)
    elif args.command in {"diagnose", "upload", "submit"}:
        _check(args.paid, "Cloud mutation requires an explicit --paid flag")
        if args.command == "diagnose":
            result = diagnose(args.profile, args.wallet_credits, args.wallet_at_utc)
        elif args.command == "upload":
            result = upload(args.profile, args.wallet_credits, args.wallet_at_utc)
        else:
            result = submit(args.profile, args.wallet_credits, args.wallet_at_utc)
    elif args.command == "diagnostic-report":
        result = audit_diagnostics(checked_client(), args.profile, _read(args.profile))
    elif args.command == "status":
        result = status(args.profile)
    elif args.command == "progressive-report":
        result = progressive_report(args.profile)
    else:
        result = report(args.profile)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
