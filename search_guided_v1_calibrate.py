"""Guarded, detached 15×8 search-guided full-game reward calibration.

``plan`` is local. ``budget``, ``status``, and ``report`` only read cloud
resources. ``diagnose``, ``upload``, and ``submit`` are explicit paid actions.
This evaluation never trains, deploys, or changes the playable bot.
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
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.dataset import load_pilot_state
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              SOURCE_TRAINING_ID, checked_client,
                              posted_costs, project_id, runtime_digest,
                              source_checkpoint)
from search_guided_v1.calibration_audit import audit_case, summarize
from search_guided_v1.calibration_spec import (REPEATS, SPEC_NAME, STATES,
                                               TASK_COUNT, build_spec, task_spec)
from search_guided_v1.harness import REWARD_NAME
from search_guided_v1.packaging import stage_runtime


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-search-guided-v1-calibration-state.json"
REPORT = ROOT / "search_guided_v1_calibration_report.json"
FROZEN_RUNTIME_SHA256 = "d4e081512a8d2bcb05d939540ea873327988d3490be659f5c8a9a5f885152fc9"
FROZEN_MANIFEST_SHA256 = "c4fe2b1b7f3ea4a7e7d5f134d0a34a1aa52a145f308a1cb1f7b2d9fe99478034"
DIAGNOSTIC_STATES = (0, 1, 3, 9, 14)
OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_num_tasks": TASK_COUNT,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 8,
}
CEILING_USD = 1000.0
RESERVE_USD = 325.0
CALIBRATION_PLANNING_FLOOR_USD = 60.0
HISTORICAL_200_GAME_ALLOWANCE_USD = 17.37907528


def manifest_sha256() -> str:
    spec = build_spec()
    manifest = {
        "name": spec.name, "description": spec.description,
        "runtime": "DockerfileBuild:Dockerfile",
        "tasks": [{"name": task.name, "split": task.split,
                   "command": task.run_command, "tags": task.tags}
                  for task in spec.tasks],
    }
    return hashlib.sha256(json.dumps(manifest, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def staged_sha256() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-search-guided-plan-") as directory:
        return runtime_digest(stage_runtime(directory))


def local_identity() -> tuple[str, str]:
    digest, manifest = staged_sha256(), manifest_sha256()
    if (not FROZEN_RUNTIME_SHA256 or not FROZEN_MANIFEST_SHA256 or
            digest != FROZEN_RUNTIME_SHA256 or
            manifest != FROZEN_MANIFEST_SHA256):
        raise RuntimeError("Search-guided runtime or task manifest differs from frozen offline review")
    return digest, manifest


def read_state() -> dict:
    if not STATE.is_file():
        return {}
    state = json.loads(STATE.read_text())
    if not isinstance(state, dict):
        raise RuntimeError("Malformed search-guided calibration launcher state")
    return state


def write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def require_state(digest: str, manifest: str) -> dict:
    saved = read_state()
    if saved and (saved.get("runtime_sha256") != digest or
                  saved.get("manifest_sha256") != manifest or
                  saved.get("checkpoint_id") != SOURCE_CHECKPOINT_ID):
        raise RuntimeError("Saved calibration belongs to another runtime, manifest, or checkpoint")
    saved.setdefault("runtime_sha256", digest)
    saved.setdefault("manifest_sha256", manifest)
    saved.setdefault("checkpoint_id", SOURCE_CHECKPOINT_ID)
    return saved


def key(operation: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG}/{SPEC_NAME}/{FROZEN_RUNTIME_SHA256}/"
                                    f"{FROZEN_MANIFEST_SHA256}/{SOURCE_CHECKPOINT_ID}/{operation}"))


def budget_gate(client: Client) -> dict:
    posted, by_run = posted_costs(client)
    historical_current = max(
        HISTORICAL_200_GAME_ALLOWANCE_USD,
        sum(by_run.get(run_id, 0.0) for run_id in (
            "evr_082271bc6c314fe5b2514f7d063398e5",
            "evr_f21c9e275bdb42fb90af3ebe0820e2b7")),
    )
    per_game_reference = historical_current / 200
    planned = max(CALIBRATION_PLANNING_FLOOR_USD,
                  3 * TASK_COUNT * per_game_reference)
    result = {
        "posted_organization_usd": round(posted, 2),
        "calibration_plus_diagnostics_planning_usd": round(planned, 2),
        "historical_200_game_reference_usd": round(historical_current, 4),
        "reserve_usd": RESERVE_USD, "credit_ceiling_usd": CEILING_USD,
        "unposted_or_running_costs_included": False,
        "diagnostic_billing_rows_guaranteed": False,
        "passes": posted + planned + RESERVE_USD <= CEILING_USD,
    }
    if not result["passes"]:
        raise RuntimeError(f"Search-guided calibration budget failed: {json.dumps(result)}")
    return result


def verify_diagnostics(client: Client, saved: dict) -> dict:
    records = saved.get("diagnostics", {})
    if set(records) != {str(i) for i in DIAGNOSTIC_STATES}:
        raise RuntimeError("Five representative managed diagnostics are required")
    rows = []
    for state_id in DIAGNOSTIC_STATES:
        diagnostic_id = records[str(state_id)].get("id")
        if not diagnostic_id or client.diagnostics.get_status(diagnostic_id).status != "completed":
            raise RuntimeError(f"Diagnostic state {state_id} is incomplete")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if report.failure or report.base_model_slug != MODEL or len(report.tasks or []) != 1:
            raise RuntimeError(f"Diagnostic {state_id} has no clean Qwen task")
        item = report.tasks[0]
        if (item.status != "completed" or item.termination_reason != "ENV_DONE" or
                item.reward not in (0.0, 1.0) or item.failure or
                not item.trajectory_id):
            raise RuntimeError(f"Diagnostic {state_id} lacks a native completed game")
        actor = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = audit_case(item, actor, state_id=state_id, repeat_id=0)
        if row["invalid_actor"] or row["shots"] < 1 or row["actor_calls"] < 1:
            raise RuntimeError(f"Diagnostic {state_id} did not play a guarded actor shot")
        rows.append(row)
    return {"native_diagnostics": len(rows),
            "played_shots": sum(row["shots"] for row in rows),
            "actor_calls": sum(row["actor_calls"] for row in rows)}


def verify_spec(client: Client, project: str, bench_id: str) -> tuple[dict[str, tuple[int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    local = build_spec()
    if (spec.name != SPEC_NAME or spec.description != local.description or
            spec.agent_id != project or
            not client.specs.retrieve_readiness(bench_id).ready):
        raise RuntimeError("Uploaded calibration spec has the wrong identity or is not ready")
    expected = {(task.split, task.name): task for task in local.tasks}
    found = set()
    runtimes = set()
    mapping = {}
    for item in client.specs.tasks.list(bench_id, limit=100):
        label = item.label or ""
        identity = (item.split, label)
        task = expected.get(identity)
        if (task is None or identity in found or not item.task_id or
                item.task_id in mapping or not item.runtime_id or
                item.build_status != "ready" or
                item.run_command != task.run_command or
                {category.label for category in item.task_categories or []} != set(task.tags) or
                item.env_vars not in (None, {})):
            raise RuntimeError(f"Uploaded calibration task differs: {label}")
        found.add(identity)
        runtimes.add(item.runtime_id)
        if item.split == "test":
            suffix = label.rsplit("-s", 1)[-1]
            state_text, repeat_text = suffix.split("-r")
            mapping[item.task_id] = (int(state_text), int(repeat_text))
    if (found != set(expected) or len(runtimes) != 1 or
            len(mapping) != TASK_COUNT or
            set(mapping.values()) != {(i, r) for i in range(STATES)
                                      for r in range(REPEATS)}):
        raise RuntimeError("Calibration lacks exactly 15+120 unique tasks on one runtime")
    runtime_id = next(iter(runtimes))
    matches = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(matches) != 1 or not matches[0].content_hash:
        raise RuntimeError("Uploaded calibration runtime has no cloud content hash")
    return mapping, matches[0].content_hash


def require_spec(client: Client, project: str, saved: dict) -> tuple[str, dict, str]:
    bench_id = saved.get("bench_id")
    if not bench_id:
        raise RuntimeError("Upload the pinned calibration spec first")
    mapping, cloud_hash = verify_spec(client, project, bench_id)
    if saved.get("cloud_runtime_content_hash") != cloud_hash:
        raise RuntimeError("Uploaded runtime differs from pinned cloud content hash")
    return bench_id, mapping, cloud_hash


def report_eval(client: Client, project: str, saved: dict) -> dict:
    bench_id, mapping, cloud_hash = require_spec(client, project, saved)
    run_id = saved.get("eval_id")
    if not run_id:
        raise RuntimeError("No calibration eval was submitted")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.training_run_id != SOURCE_TRAINING_ID or
            run.deployment_id is not None or
            run.total_rollouts != TASK_COUNT or selection is None or
            selection.split != "test" or
            selection.available_task_count != TASK_COUNT or
            selection.selected_task_count != TASK_COUNT):
        raise RuntimeError("Calibration eval differs from exact step49 test selection")
    if run.options is None or {name: getattr(run.options, name, None)
                               for name in OPTIONS} != OPTIONS:
        raise RuntimeError("Calibration eval options differ from pinned temp1.0 full game")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != TASK_COUNT or
            progress.terminal_rollouts != TASK_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != TASK_COUNT or
            any(getattr(live, name, None) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Calibration has ungraded or unfinished attempts")
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != TASK_COUNT or
            {item.task_id for item in rewards} != set(mapping) or
            len({item.task_id for item in rewards}) != TASK_COUNT or
            len({item.trajectory_id for item in rewards}) != TASK_COUNT):
        raise RuntimeError("Calibration lacks one unique native reward per task")
    metadata = list(client.trajectories.list(eval_run_id=run_id, limit=100))
    if (len(metadata) != TASK_COUNT or
            {item.trajectory_id for item in metadata} !=
            {item.trajectory_id for item in rewards} or
            any(item.status != "completed" or item.termination_reason != "ENV_DONE"
                for item in metadata)):
        raise RuntimeError("Calibration has extra, failed, or missing native trajectories")
    cases = []
    for item in rewards:
        actor = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        state_id, repeat_id = mapping[item.task_id]
        cases.append(audit_case(item, actor, state_id=state_id,
                                repeat_id=repeat_id))
    summary = summarize(cases)
    if (run.reward_mean is None or not math.isfinite(run.reward_mean) or
            abs(run.reward_mean - summary["mean_win_reward"]) > 0.000001):
        raise RuntimeError("Native run mean and audited winner grades disagree")
    return {"version": "search-guided-v1-calibration-native-report",
            "eval_id": run_id, "bench_id": bench_id,
            "source_training_id": SOURCE_TRAINING_ID,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": FROZEN_RUNTIME_SHA256,
            "manifest_sha256": FROZEN_MANIFEST_SHA256,
            "cloud_runtime_content_hash": cloud_hash,
            "inference_options": OPTIONS, "summary": summary,
            "cases": sorted(cases, key=lambda row: (row["state_id"], row["repeat_id"]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "diagnose",
                                            "upload", "submit", "status", "report"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    digest, manifest = local_identity()
    if args.command == "plan":
        spec = build_spec()
        print(json.dumps({
            "spec": spec.name, "runtime_sha256": digest,
            "manifest_sha256": manifest,
            "train_placeholder_tasks": STATES, "test_tasks": TASK_COUNT,
            "test_state_ids": [0, STATES - 1],
            "repeat_ids": [0, REPEATS - 1],
            "diagnostic_states": [
                {"id": i, "scenario": load_pilot_state(i, "test")["scenario"],
                 "seat": load_pilot_state(i, "test")["turn"]}
                for i in DIAGNOSTIC_STATES],
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "reward_component": REWARD_NAME,
            "inference_options": OPTIONS,
            "no_cloud_resource_created": True,
        }, indent=2))
        return
    client = checked_client()
    project = project_id(client)
    saved = require_state(digest, manifest)
    if args.command == "budget":
        print(json.dumps(budget_gate(client), indent=2))
        return
    if args.command == "status":
        statuses = {name: client.diagnostics.get_status(record["id"]).status
                    for name, record in saved.get("diagnostics", {}).items()
                    if record.get("id")}
        payload = {"diagnostics": statuses,
                   "bench_id": saved.get("bench_id"),
                   "eval_id": saved.get("eval_id")}
        if saved.get("eval_id"):
            run = client.evals.runs.retrieve(saved["eval_id"])
            progress = client.evals.runs.progress(saved["eval_id"])
            payload.update(eval_status=run.status,
                           scored_rollouts=progress.live.scored_rollouts
                           if progress.live else None,
                           remaining_rollouts=progress.remaining_rollouts)
        print(json.dumps(payload, indent=2))
        return
    if args.command == "report":
        report = report_eval(client, project, saved)
        output = args.output or REPORT
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"report": str(output.resolve()),
                          "summary": report["summary"]}, indent=2))
        return
    source_checkpoint(client, project)
    if args.command == "diagnose":
        print("Budget:", json.dumps(budget_gate(client)), flush=True)
        with locked_state():
            saved = require_state(digest, manifest)
            records = saved.setdefault("diagnostics", {})
            for state_id in DIAGNOSTIC_STATES:
                name = str(state_id)
                record = records.setdefault(name, {})
                if record.get("id"):
                    continue
                if record.get("submitted"):
                    raise RuntimeError(f"Diagnostic {state_id} receipt may be lost; inspect Trajectory")
                record["submitted"] = True
                write_state(saved)
                with tempfile.TemporaryDirectory(prefix="pool-search-guided-diag-") as folder:
                    runtime_root = stage_runtime(folder)
                    if runtime_digest(runtime_root) != digest:
                        raise RuntimeError("Runtime changed during diagnostic staging")
                    receipt = start_task_diagnostic(
                        client, task_spec(state_id, 0, "test", with_runtime=True),
                        agent_id=project, root=runtime_root,
                        base_model_slug=MODEL,
                        options={name: value for name, value in OPTIONS.items()
                                 if not name.startswith("val_")},
                    )
                record["id"] = receipt.benchmark_diagnostic_id
                write_state(saved)
        print(json.dumps({"diagnostics": saved["diagnostics"],
                          "note": "Diagnostics exercise base Qwen, not step49."}, indent=2))
        return
    verify_diagnostics(client, saved)
    if args.command == "upload":
        print("Budget:", json.dumps(budget_gate(client)), flush=True)
        with locked_state():
            saved = require_state(digest, manifest)
            if not saved.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix="pool-search-guided-upload-") as folder:
                    runtime_root = stage_runtime(folder)
                    if runtime_digest(runtime_root) != digest:
                        raise RuntimeError("Runtime changed during upload staging")
                    if saved.get("upload_operation_id"):
                        operation = get_operation(client, saved["upload_operation_id"])
                    else:
                        operation = start_push(
                            client, build_spec(), agent_id=project,
                            root=runtime_root, build_images=True,
                            idempotency_key=key("upload"))
                        saved["upload_operation_id"] = operation.id
                        write_state(saved)
                    try:
                        result = operation.result(timeout=45 * 60)
                    except TimeoutError:
                        print(json.dumps({"upload_pending": operation.id}, indent=2))
                        return
                    saved["bench_id"] = result.status.bench_id
                    if not saved["bench_id"]:
                        raise RuntimeError("Completed upload lacks bench ID")
                    write_state(saved)
            mapping, cloud_hash = verify_spec(client, project, saved["bench_id"])
            if len(mapping) != TASK_COUNT or saved.get("cloud_runtime_content_hash") not in (None, cloud_hash):
                raise RuntimeError("Cloud runtime content hash changed")
            saved["cloud_runtime_content_hash"] = cloud_hash
            write_state(saved)
        print(json.dumps({"bench_id": saved["bench_id"],
                          "cloud_runtime_content_hash": cloud_hash,
                          "url": PlatformLinks(ORG).spec(project, saved["bench_id"])}, indent=2))
        return
    if args.command == "submit":
        bench_id, _, _ = require_spec(client, project, saved)
        print("Budget:", json.dumps(budget_gate(client)), flush=True)
        with locked_state():
            saved = require_state(digest, manifest)
            if not saved.get("eval_id"):
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                    task_split="test", options=OPTIONS,
                    display_name="Step49 Qwen vs private search24, 15x8 full games",
                    idempotency_key=key(f"eval/{bench_id}"),
                )
                saved["eval_id"] = receipt.eval_run_id
                write_state(saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": PlatformLinks(ORG).evaluation(saved["eval_id"]),
                          "detached_cloud_eval": True}, indent=2))


if __name__ == "__main__":
    main()
