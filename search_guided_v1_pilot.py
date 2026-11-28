"""Prospective, guarded five-step search24 full-game GSPO pilot.

``plan`` is offline. ``budget``, ``status``, and reports are read-only.
``upload``, ``baseline``, ``pilot``, and ``checkpoint-eval`` submit cloud work
only when explicitly named. No cloud command runs on import.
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
from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.dataset import load_pilot_state, pilot_selection
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              SOURCE_TRAINING_ID, checked_client, posted_costs,
                              project_id, runtime_digest, source_checkpoint,
                              verified_checkpoint)
from search_guided_pilot_v1.audit import (BATCH_SIZE, EVAL_OPTIONS, GROUP_SIZE,
                                          INFERENCE, NOMINAL_TRAIN_ROLLOUTS,
                                          PILOT_STEPS, SMOKE_OPTIONS, SMOKE_TASKS,
                                          TRAIN_OPTIONS, audit_eval, audit_smoke,
                                          audit_training, paired_checkpoint_gate)
from search_guided_pilot_v1.packaging import stage_runtime
from search_guided_v1.spec import (EVAL_SPEC_NAME, EXPLORATORY_TEST_COUNT,
                                   TEST_COUNT, TRAIN_COUNT, TRAIN_SPEC_NAME,
                                   build_spec, task_spec)
from search_guided_v1_calibrate import (FROZEN_MANIFEST_SHA256,
                                        FROZEN_RUNTIME_SHA256,
                                        STATE as CALIBRATION_STATE,
                                        report_eval as audit_calibration_run,
                                        verify_spec as verify_calibration_spec)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-search-guided-v1-pilot-state.json"
CALIBRATION_REPORT = ROOT / "search_guided_v1_calibration_report.json"
FROZEN_TRAIN_MANIFEST_SHA256 = "7a0b3197ccc6825ef72c97c8d3a33acb587568bacf0090324cbeae082a4bee80"
FROZEN_EVAL_MANIFEST_SHA256 = "ef3e5e0d6e5c33ca61232aa41a2a1b7968f46d3ad6d5c03bcc4e4c1182a3dd19"
TRAIN_ROLLOUT_ALLOWANCE = 1113
VALIDATION_ROLLOUT_ALLOWANCE = 2 * EXPLORATORY_TEST_COUNT
CEILING_USD = 1000.0
RESERVE_USD = 325.0
MODEL_UNIT_FLOOR_USD = 0.006
OPTIMIZER_ALLOWANCE_USD = 15.0
MARGIN = 3.0


def manifest_sha256(purpose: str) -> str:
    spec = build_spec(purpose=purpose)
    data = {"name": spec.name, "description": spec.description,
            "runtime": "DockerfileBuild:Dockerfile",
            "tasks": [{"name": item.name, "split": item.split,
                       "command": item.run_command, "tags": item.tags}
                      for item in spec.tasks]}
    return hashlib.sha256(json.dumps(data, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def staged_sha256() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-search24-pilot-plan-") as directory:
        return runtime_digest(stage_runtime(directory))


def local_identity() -> dict:
    digest = staged_sha256()
    train_manifest = manifest_sha256("train")
    eval_manifest = manifest_sha256("eval")
    if (digest != FROZEN_RUNTIME_SHA256 or
            train_manifest != FROZEN_TRAIN_MANIFEST_SHA256 or
            eval_manifest != FROZEN_EVAL_MANIFEST_SHA256):
        raise RuntimeError("Search24 pilot runtime or manifests differ from frozen offline review")
    train = build_spec(purpose="train")
    evaluation = build_spec(purpose="eval")
    if (len(train.tasks) != TRAIN_COUNT + EXPLORATORY_TEST_COUNT or
            len(evaluation.tasks) != TRAIN_COUNT + TEST_COUNT or
            {int(item.name[-6:]) for item in train.tasks if item.split == "test"} !=
            set(range(EXPLORATORY_TEST_COUNT)) or
            {int(item.name[-6:]) for item in evaluation.tasks if item.split == "test"} !=
            set(range(TEST_COUNT))):
        raise RuntimeError("Search24 pilot train/test splits are not exact")
    source = pilot_selection()
    if (len(source["train"]) != TRAIN_COUNT or
            len(source["test"]) != TEST_COUNT or
            set(source["train"]) & set(source["test"]) or
            len({load_pilot_state(i, "test")["state_sha256"]
                 for i in range(TEST_COUNT)}) != TEST_COUNT):
        raise RuntimeError("Immutable decision-v10 train/test selection drifted")
    return {"runtime_sha256": digest,
            "train_manifest_sha256": train_manifest,
            "eval_manifest_sha256": eval_manifest}


def read_state() -> dict:
    if not STATE.is_file():
        return {}
    value = json.loads(STATE.read_text())
    if not isinstance(value, dict):
        raise RuntimeError("Malformed search24 pilot launcher state")
    return value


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


def require_state(identity: dict) -> dict:
    saved = read_state()
    for key, expected in {**identity,
                          "checkpoint_id": SOURCE_CHECKPOINT_ID}.items():
        if key in saved and saved[key] != expected:
            raise RuntimeError(f"Saved pilot state has another {key}")
        saved.setdefault(key, expected)
    return saved


def key(operation: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{TRAIN_SPEC_NAME}/{FROZEN_RUNTIME_SHA256}/"
                     f"{FROZEN_TRAIN_MANIFEST_SHA256}/"
                     f"{FROZEN_EVAL_MANIFEST_SHA256}/"
                     f"{SOURCE_CHECKPOINT_ID}/{operation}"))


def calibration_report(path: Path = CALIBRATION_REPORT) -> tuple[dict, str]:
    if not path.is_file() or not CALIBRATION_STATE.is_file():
        raise RuntimeError("The strict 120-game native calibration report is required")
    raw = path.read_bytes()
    result = json.loads(raw)
    saved = json.loads(CALIBRATION_STATE.read_text())
    summary = result.get("summary", {})
    cases = result.get("cases", [])
    if (result.get("version") != "search-guided-v1-calibration-native-report" or
            result.get("eval_id") != saved.get("eval_id") or
            result.get("bench_id") != saved.get("bench_id") or
            result.get("checkpoint_id") != SOURCE_CHECKPOINT_ID or
            result.get("source_training_id") != SOURCE_TRAINING_ID or
            result.get("runtime_sha256") != FROZEN_RUNTIME_SHA256 or
            result.get("manifest_sha256") != FROZEN_MANIFEST_SHA256 or
            result.get("cloud_runtime_content_hash") !=
            saved.get("cloud_runtime_content_hash") or
            summary.get("native_env_done_rollouts") != 120 or
            summary.get("states") != 15 or summary.get("repeats_per_state") != 8 or
            summary.get("invalid_actor_forfeits", 1000) > 5 or
            summary.get("states_with_valid_distinct_action_outcome_variation", 0) < 8 or
            summary.get("passes_training_screen") is not True or
            not isinstance(cases, list) or len(cases) != 120 or
            {(row.get("state_id"), row.get("repeat_id")) for row in cases} !=
            {(i, r) for i in range(15) for r in range(8)}):
        raise RuntimeError("Search24 full-game calibration has not passed its native gate")
    return result, hashlib.sha256(raw).hexdigest()


def require_remote_calibration(client: Client, project: str,
                               local_report: dict) -> None:
    saved = json.loads(CALIBRATION_STATE.read_text())
    mapping, cloud_hash = verify_calibration_spec(client, project, saved["bench_id"])
    run = client.evals.runs.retrieve(saved["eval_id"])
    progress = client.evals.runs.progress(saved["eval_id"])
    live = progress.live
    if (len(mapping) != 120 or cloud_hash != saved["cloud_runtime_content_hash"] or
            run.status != "completed" or run.agent_id != project or
            run.bench_id != saved["bench_id"] or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            progress.terminal_rollouts != 120 or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != 120 or
            live.failed_rollouts != 0 or live.cancelled_rollouts != 0 or
            local_report["cloud_runtime_content_hash"] != cloud_hash):
        raise RuntimeError("Calibration report no longer matches completed remote run")


def verify_spec(client: Client, project: str, bench_id: str,
                purpose: str) -> tuple[dict[str, tuple[str, int]], str]:
    local = build_spec(purpose=purpose)
    remote = client.specs.retrieve(bench_id)
    if (remote.name != local.name or remote.description != local.description or
            remote.agent_id != project or
            not client.specs.retrieve_readiness(bench_id).ready):
        raise RuntimeError(f"Pilot {purpose} spec identity or readiness differs")
    expected = {(task.split, task.name): task for task in local.tasks}
    mapping = {}
    seen = set()
    runtimes = set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        identity = (item.split, item.label)
        task = expected.get(identity)
        if (task is None or identity in seen or not item.task_id or
                item.task_id in mapping or not item.runtime_id or
                item.build_status != "ready" or
                item.run_command != task.run_command or
                {category.label for category in item.task_categories or []} !=
                set(task.tags) or item.env_vars not in (None, {})):
            raise RuntimeError(f"Pilot {purpose} remote task differs: {item.label}")
        seen.add(identity)
        runtimes.add(item.runtime_id)
        mapping[item.task_id] = (item.split, int(item.label[-6:]))
    if seen != set(expected) or len(runtimes) != 1:
        raise RuntimeError(f"Pilot {purpose} has missing or mixed-runtime tasks")
    runtime_id = next(iter(runtimes))
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("Pilot remote runtime lacks content hash")
    return mapping, runtime[0].content_hash


def require_spec(client: Client, project: str, saved: dict,
                 purpose: str) -> tuple[str, str]:
    bench_id = saved.get(f"{purpose}_bench_id")
    if not bench_id:
        raise RuntimeError(f"Upload the pinned {purpose} spec first")
    _, cloud_hash = verify_spec(client, project, bench_id, purpose)
    calibration_state = json.loads(CALIBRATION_STATE.read_text())
    if (saved.get(f"{purpose}_cloud_runtime_content_hash") != cloud_hash or
            calibration_state.get("cloud_runtime_content_hash") != cloud_hash):
        raise RuntimeError("Pilot spec runtime differs from pinned calibration runtime")
    return bench_id, cloud_hash


def in_flight_runs(client: Client, *, project: str) -> list[dict]:
    """Scan visible org specs for unpriced active eval or training runs."""
    active = []
    for spec in client.specs.list(limit=100):
        for run in client.evals.runs.list(spec.bench_id, limit=100):
            if run.status not in ("completed", "failed", "cancelled"):
                active.append({"kind": "eval", "id": run.eval_run_id,
                               "status": run.status, "project_id": spec.agent_id})
        for run in client.rl.runs.list(spec.bench_id, limit=100):
            if run.status not in ("succeeded", "failed", "cancelled"):
                active.append({"kind": "training", "id": run.training_run_id,
                               "status": run.status, "project_id": spec.agent_id})
    return active


def cost_gate(client: Client, project: str, saved: dict,
              *, require_smoke_posted: bool = False,
              require_baseline_posted: bool = False,
              require_pilot_posted: bool = False) -> dict:
    report, report_sha = calibration_report()
    require_remote_calibration(client, project, report)
    posted, by_run = posted_costs(client)
    cal_id = report["eval_id"]
    cal_usd = by_run.get(cal_id, 0.0)
    if cal_usd <= 0:
        raise RuntimeError("Calibration same-spec bill has not posted; no pilot projection yet")
    smoke_id = saved.get("smoke_eval_id")
    smoke_usd = by_run.get(smoke_id, 0.0) if smoke_id else 0.0
    if require_smoke_posted and smoke_usd <= 0:
        raise RuntimeError("Five-game same-spec smoke bill has not posted")
    baseline_id = saved.get("baseline_eval_id")
    baseline_usd = by_run.get(baseline_id, 0.0) if baseline_id else 0.0
    if require_baseline_posted and baseline_usd <= 0:
        raise RuntimeError("Same-spec 75-game baseline bill has not posted")
    pilot_id = saved.get("pilot_training_id")
    pilot_usd = by_run.get(pilot_id, 0.0) if pilot_id else 0.0
    if require_pilot_posted and pilot_usd <= 0:
        raise RuntimeError("Five-step pilot bill has not posted")
    unit = max(MODEL_UNIT_FLOOR_USD, cal_usd / 120,
               smoke_usd / SMOKE_TASKS if smoke_usd else 0.0,
               baseline_usd / TEST_COUNT if baseline_usd else 0.0)
    remaining = ((0 if pilot_usd > 0 else
                  TRAIN_ROLLOUT_ALLOWANCE + VALIDATION_ROLLOUT_ALLOWANCE) +
                 TEST_COUNT + (0 if baseline_usd > 0 else TEST_COUNT) +
                 (0 if smoke_usd > 0 else SMOKE_TASKS))
    projected = MARGIN * remaining * unit + OPTIMIZER_ALLOWANCE_USD
    active = in_flight_runs(client, project=project)
    result = {
        "posted_organization_usd": round(posted, 2),
        "calibration_run_id": cal_id,
        "calibration_posted_usd": round(cal_usd, 4),
        "same_spec_smoke_posted_usd": round(smoke_usd, 4) if smoke_usd else None,
        "baseline_posted_usd": round(baseline_usd, 4) if baseline_usd else None,
        "pilot_posted_usd": round(pilot_usd, 4) if pilot_usd else None,
        "same_spec_per_game_reference_usd": round(unit, 6),
        "projected_75_game_baseline_usd_with_3x_margin":
            round(MARGIN * TEST_COUNT * unit, 2),
        "training_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
        "nominal_training_rollouts": NOMINAL_TRAIN_ROLLOUTS,
        "remaining_rollout_allowance": remaining,
        "projected_remaining_usd_with_3x_rollouts_and_optimizer": round(projected, 2),
        "optimizer_allowance_usd": OPTIMIZER_ALLOWANCE_USD,
        "reserve_usd": RESERVE_USD, "credit_ceiling_usd": CEILING_USD,
        "visible_active_organization_runs": active,
        "unposted_diagnostic_charges_included": False,
        "calibration_report_sha256": report_sha,
        "passes": posted + projected + RESERVE_USD <= CEILING_USD and not active,
    }
    if not result["passes"]:
        raise RuntimeError(f"Search24 pilot budget or active-run gate failed: {json.dumps(result)}")
    return result


def print_report(result: dict, output: Path | None) -> None:
    if output is not None:
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")
        temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, output)
        print(json.dumps({"report": str(output.resolve()),
                          "summary": {k: v for k, v in result.items()
                                      if k not in ("cases", "step_rows")}}, indent=2))
    else:
        print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "upload",
                                            "smoke", "smoke-report",
                                            "baseline", "baseline-report",
                                            "pilot", "pilot-report",
                                            "checkpoint-eval", "checkpoint-report",
                                            "status"))
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    identity = local_identity()
    if args.command == "plan":
        print(json.dumps({"specs": {"train": TRAIN_SPEC_NAME,
                                    "eval": EVAL_SPEC_NAME},
                          **identity,
                          "train_states": TRAIN_COUNT,
                          "exploratory_validation_test_ids": [0, 14],
                          "independent_test_ids": [15, 74],
                          "calibration_report_required": str(CALIBRATION_REPORT),
                          "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
                          "pilot_steps": PILOT_STEPS,
                          "train_options": TRAIN_OPTIONS,
                          "smoke_options": SMOKE_OPTIONS,
                          "eval_options": EVAL_OPTIONS,
                          "nominal_training_rollouts": NOMINAL_TRAIN_ROLLOUTS,
                          "training_rollout_allowance": TRAIN_ROLLOUT_ALLOWANCE,
                          "no_cloud_resource_created": True}, indent=2))
        return
    client = checked_client()
    project = project_id(client)
    saved = require_state(identity)
    if args.command == "status":
        payload = {"calibration_report_exists": CALIBRATION_REPORT.is_file(),
                   "train_bench_id": saved.get("train_bench_id"),
                   "eval_bench_id": saved.get("eval_bench_id"),
                   "smoke_eval_id": saved.get("smoke_eval_id"),
                   "baseline_eval_id": saved.get("baseline_eval_id"),
                   "pilot_training_id": saved.get("pilot_training_id"),
                   "checkpoint_eval_ids": saved.get("checkpoint_evals", {})}
        if saved.get("smoke_eval_id"):
            payload["smoke_status"] = client.evals.runs.retrieve(
                saved["smoke_eval_id"]).status
        if saved.get("baseline_eval_id"):
            payload["baseline_status"] = client.evals.runs.retrieve(
                saved["baseline_eval_id"]).status
        if saved.get("pilot_training_id"):
            payload["pilot_status"] = client.rl.runs.retrieve(
                saved["pilot_training_id"]).status
        print(json.dumps(payload, indent=2))
        return
    if args.command == "budget":
        print(json.dumps(cost_gate(client, project, saved), indent=2))
        return
    report, report_sha = calibration_report()
    require_remote_calibration(client, project, report)
    if args.command == "upload":
        print("Budget:", json.dumps(cost_gate(client, project, saved)), flush=True)
        with locked_state():
            saved = require_state(identity)
            with tempfile.TemporaryDirectory(prefix="pool-search24-pilot-upload-") as directory:
                runtime_root = stage_runtime(directory)
                if runtime_digest(runtime_root) != FROZEN_RUNTIME_SHA256:
                    raise RuntimeError("Pilot staged runtime changed during upload")
                for purpose in ("train", "eval"):
                    bench_key = f"{purpose}_bench_id"
                    operation_key = f"{purpose}_operation_id"
                    cloud_key = f"{purpose}_cloud_runtime_content_hash"
                    if not saved.get(bench_key):
                        if saved.get(operation_key):
                            operation = get_operation(client, saved[operation_key])
                        else:
                            operation = start_push(
                                client, build_spec(purpose=purpose),
                                agent_id=project, root=runtime_root,
                                build_images=True,
                                idempotency_key=key(f"upload/{purpose}"))
                            saved[operation_key] = operation.id
                            write_state(saved)
                        try:
                            result = operation.result(timeout=45 * 60)
                        except TimeoutError:
                            print(json.dumps({"upload_pending": operation.id,
                                              "purpose": purpose}))
                            return
                        saved[bench_key] = result.status.bench_id
                        if not saved[bench_key]:
                            raise RuntimeError("Completed upload has no bench ID")
                        write_state(saved)
                    _, cloud_hash = verify_spec(client, project,
                                                saved[bench_key], purpose)
                    if saved.get(cloud_key) not in (None, cloud_hash):
                        raise RuntimeError("Pilot cloud runtime content hash changed")
                    if cloud_hash != report["cloud_runtime_content_hash"]:
                        raise RuntimeError("Pilot runtime differs from calibration runtime")
                    saved[cloud_key] = cloud_hash
                    write_state(saved)
        print(json.dumps({"train_bench_id": saved["train_bench_id"],
                          "eval_bench_id": saved["eval_bench_id"],
                          "cloud_runtime_content_hash": saved["train_cloud_runtime_content_hash"],
                          "train_url": PlatformLinks(ORG).spec(project, saved["train_bench_id"]),
                          "eval_url": PlatformLinks(ORG).spec(project, saved["eval_bench_id"])}, indent=2))
        return
    if args.command == "smoke":
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        source_checkpoint(client, project)
        print("Budget:", json.dumps(cost_gate(client, project, saved)), flush=True)
        with locked_state():
            saved = require_state(identity)
            if not saved.get("smoke_eval_id"):
                receipt = client.evals.create(
                    bench_id=eval_bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                    task_split="test", options=SMOKE_OPTIONS,
                    display_name="Search24 step49 same-spec five-game cost smoke",
                    idempotency_key=key(f"smoke/{eval_bench_id}"))
                saved["smoke_eval_id"] = receipt.eval_run_id
                saved["calibration_report_sha256"] = report_sha
                write_state(saved)
        print(json.dumps({"smoke_eval_id": saved["smoke_eval_id"],
                          "url": PlatformLinks(ORG).evaluation(saved["smoke_eval_id"])}, indent=2))
        return
    if args.command == "smoke-report":
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        if not saved.get("smoke_eval_id"):
            raise RuntimeError("No same-spec smoke was submitted")
        result = audit_smoke(client, project=project, bench_id=eval_bench_id,
                             run_id=saved["smoke_eval_id"])
        print_report(result, args.output)
        return
    if args.command == "baseline":
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        source_checkpoint(client, project)
        if not saved.get("smoke_eval_id"):
            raise RuntimeError("The five-game same-spec cost smoke is required")
        smoke = audit_smoke(client, project=project, bench_id=eval_bench_id,
                            run_id=saved["smoke_eval_id"])
        print("Smoke:", json.dumps({k: v for k, v in smoke.items() if k != "cases"}),
              "Budget:", json.dumps(cost_gate(client, project, saved,
                                               require_smoke_posted=True)), flush=True)
        with locked_state():
            saved = require_state(identity)
            if not saved.get("baseline_eval_id"):
                receipt = client.evals.create(
                    bench_id=eval_bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                    task_split="test", options=EVAL_OPTIONS,
                    display_name="Search24 full-game step49 baseline, 75 states",
                    idempotency_key=key(f"baseline/{eval_bench_id}"))
                saved["baseline_eval_id"] = receipt.eval_run_id
                saved["calibration_report_sha256"] = report_sha
                write_state(saved)
        print(json.dumps({"baseline_eval_id": saved["baseline_eval_id"],
                          "url": PlatformLinks(ORG).evaluation(saved["baseline_eval_id"])}, indent=2))
        return
    if args.command == "baseline-report":
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        if not saved.get("baseline_eval_id"):
            raise RuntimeError("No baseline eval was submitted")
        result = audit_eval(client, project=project, bench_id=eval_bench_id,
                            run_id=saved["baseline_eval_id"],
                            checkpoint_id=SOURCE_CHECKPOINT_ID,
                            training_id=SOURCE_TRAINING_ID)
        print_report(result, args.output)
        return
    if args.command == "pilot":
        train_bench_id, _ = require_spec(client, project, saved, "train")
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        if (not saved.get("baseline_eval_id") or
                saved.get("calibration_report_sha256") != report_sha):
            raise RuntimeError("The exact calibrated 75-game step49 baseline is required")
        baseline = audit_eval(client, project=project, bench_id=eval_bench_id,
                              run_id=saved["baseline_eval_id"],
                              checkpoint_id=SOURCE_CHECKPOINT_ID,
                              training_id=SOURCE_TRAINING_ID)
        current = audit_calibration_run(
            client, project, json.loads(CALIBRATION_STATE.read_text()))
        if current["summary"] != report["summary"] or \
                current["eval_id"] != report["eval_id"]:
            raise RuntimeError("Calibration local report differs from fresh native replay")
        source_checkpoint(client, project)
        budget = cost_gate(client, project, saved,
                           require_smoke_posted=True,
                           require_baseline_posted=True)
        print("Baseline:", json.dumps({k: v for k, v in baseline.items()
                                        if k != "cases"}),
              "Budget:", json.dumps(budget), flush=True)
        with locked_state():
            saved = require_state(identity)
            if not saved.get("pilot_training_id"):
                receipt = client.rl.train(
                    bench_id=train_bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
                    options=TRAIN_OPTIONS,
                    display_name="Search24 private full-game Qwen five-step pilot",
                    idempotency_key=key(f"pilot/{train_bench_id}"))
                saved["pilot_training_id"] = receipt.training_run_id
                write_state(saved)
        print(json.dumps({"pilot_training_id": saved["pilot_training_id"],
                          "url": PlatformLinks(ORG).training(saved["pilot_training_id"]),
                          "detached_cloud_training": True}, indent=2))
        return
    if args.command == "pilot-report":
        train_bench_id, _ = require_spec(client, project, saved, "train")
        if not saved.get("pilot_training_id"):
            raise RuntimeError("No search24 pilot was submitted")
        result = audit_training(client, project=project, bench_id=train_bench_id,
                                run_id=saved["pilot_training_id"])
        print_report(result, args.output)
        return
    if args.command in ("checkpoint-eval", "checkpoint-report"):
        train_bench_id, _ = require_spec(client, project, saved, "train")
        eval_bench_id, _ = require_spec(client, project, saved, "eval")
        training_id = saved.get("pilot_training_id")
        checkpoint_id = args.checkpoint_id
        if not training_id or not checkpoint_id:
            raise RuntimeError("Pilot training and --checkpoint-id are required")
        checkpoint = verified_checkpoint(
            client, project=project, training_id=training_id,
            checkpoint_id=checkpoint_id,
            expected_bench_id=train_bench_id)
        if checkpoint.step_index != PILOT_STEPS:
            raise RuntimeError("Requested checkpoint is not final five-step weight")
        pilot = audit_training(client, project=project, bench_id=train_bench_id,
                               run_id=training_id)
        if not pilot["group_signal"]["passed"]:
            raise RuntimeError("Pilot had insufficient native nonflat optimizer groups")
        if args.command == "checkpoint-eval":
            print("Budget:", json.dumps(cost_gate(
                client, project, saved, require_pilot_posted=True)), flush=True)
            with locked_state():
                saved = require_state(identity)
                evals = saved.setdefault("checkpoint_evals", {})
                if checkpoint_id not in evals:
                    receipt = client.evals.create(
                        bench_id=eval_bench_id, base_model_slug=MODEL,
                        parent_checkpoint_id=checkpoint_id,
                        task_split="test", options=EVAL_OPTIONS,
                        display_name="Search24 five-step checkpoint, 75 full games",
                        idempotency_key=key(f"checkpoint/{eval_bench_id}/{checkpoint_id}"))
                    evals[checkpoint_id] = receipt.eval_run_id
                    write_state(saved)
            print(json.dumps({"checkpoint_eval_id": evals[checkpoint_id],
                              "url": PlatformLinks(ORG).evaluation(evals[checkpoint_id])}, indent=2))
            return
        run_id = saved.get("checkpoint_evals", {}).get(checkpoint_id)
        if not run_id:
            raise RuntimeError("No checkpoint eval was submitted")
        candidate = audit_eval(client, project=project, bench_id=eval_bench_id,
                               run_id=run_id, checkpoint_id=checkpoint_id,
                               training_id=training_id)
        baseline = audit_eval(client, project=project, bench_id=eval_bench_id,
                              run_id=saved["baseline_eval_id"],
                              checkpoint_id=SOURCE_CHECKPOINT_ID,
                              training_id=SOURCE_TRAINING_ID)
        candidate["paired_independent_gate"] = paired_checkpoint_gate(
            baseline, candidate)
        print_report(candidate, args.output)


if __name__ == "__main__":
    main()
