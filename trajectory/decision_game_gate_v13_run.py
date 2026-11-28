"""Idempotent launcher for a predeclared 800-game full-game gate.

``plan`` is offline. ``select`` freezes one committed pilot checkpoint and the
runtime before any gate submission. No command trains or promotes a model.
``candidate --detached`` submits while the matching baseline is running; the
reporter requires complete native audits of both runs.

Suggested sequence after choosing a candidate on decision-v11 validation:
    uv run python decision_game_gate_v13_run.py plan
    uv run python decision_game_gate_v13_run.py select --checkpoint-id cpt_...
    uv run python decision_game_gate_v13_run.py upload
    uv run python decision_game_gate_v13_run.py diagnose --seat 0
    uv run python decision_game_gate_v13_run.py diagnose --seat 1
    uv run python decision_game_gate_v13_run.py baseline
    uv run python decision_game_gate_v13_run.py candidate --detached
    uv run python -m decision_game_gate_v13.report evr_step49 evr_candidate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, RateLimitError
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_game_gate_v13.packaging import stage_runtime
from decision_game_gate_v13.openings import TEST_SEED_BASE, verify_openings
from decision_game_gate_v13.report import (BASELINE_CHECKPOINT_ID, BASELINE_TRAINING_ID,
                                          PILOT_TRAINING_ID, INFERENCE, MODEL, ORG,
                                          audit_reward, read_run, task_map)
from decision_game_gate_v13.spec import (DEFAULT_STEP49_DEPLOYMENT, SPEC_NAME, TEST_GAMES,
                                 build_spec, task_spec)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-decision-game-gate-v13-state.json"
PROJECT_NAME = "eight-ball-shot-selection"
STEP49_SOURCE_TRAINING_ID = BASELINE_TRAINING_ID


def require_selection(*, digest: str | None = None) -> dict:
    """Return the one immutable candidate selected before either evaluation."""
    selected = read_state().get("selection")
    if (not isinstance(selected, dict) or
            selected.get("training_id") != PILOT_TRAINING_ID or
            not isinstance(selected.get("checkpoint_id"), str) or
            not re.fullmatch(r"cpt_[A-Za-z0-9-]+", selected["checkpoint_id"]) or
            selected["checkpoint_id"] == BASELINE_CHECKPOINT_ID or
            not selected.get("runtime_digest")):
        raise RuntimeError("Freeze one decision-v11 candidate with select before gate evaluation")
    if digest is not None and selected["runtime_digest"] != digest:
        raise RuntimeError("Guarded gate runtime changed after candidate selection")
    return selected


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(data: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def request_key(request: dict) -> str:
    packed = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    data = read_state()
    key = request_key(request)
    operations = data.setdefault("operations", {})
    if key not in operations:
        operations[key] = {
            "request": request,
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-decision-game-v13:" + key)),
        }
        write_state(data)
    return key, operations[key]


def update(key: str, **fields: object) -> None:
    data = read_state()
    data["operations"][key].update(fields)
    write_state(data)


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def current_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-decision-game-v13-digest-") as directory:
        return runtime_digest(stage_runtime(directory))


def checked_client() -> Client:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}, got {organization}")
    return client


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT_NAME).items
               if item.name == PROJECT_NAME]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one project named {PROJECT_NAME}; found {len(matches)}")
    return matches[0].agent_id


def verified_checkpoint(client: Client, *, project: str, training_id: str,
                        checkpoint_id: str, baseline: bool = False):
    if not training_id or not checkpoint_id:
        raise ValueError("Specify both source training run and committed checkpoint")
    if baseline and (training_id != STEP49_SOURCE_TRAINING_ID or
                     checkpoint_id != BASELINE_CHECKPOINT_ID):
        raise ValueError("Baseline must use the exact playable step-49 source checkpoint")
    if not baseline and (training_id != PILOT_TRAINING_ID or
                         checkpoint_id == BASELINE_CHECKPOINT_ID):
        raise ValueError("Candidate must be a new decision-v11 pilot checkpoint")
    run = client.rl.runs.retrieve(training_id)
    if (run.agent_id != project or run.base_model_slug != MODEL or
            run.status not in {"running", "succeeded", "cancelled"}):
        raise ValueError("Source run has wrong project/model or no usable committed state")
    checkpoint = next((item for item in client.rl.checkpoints.list(training_id)
                       if item.checkpoint_id == checkpoint_id), None)
    if (checkpoint is None or checkpoint.training_run_id != training_id or
            checkpoint.base_model_slug != MODEL or not checkpoint.is_deployable):
        raise ValueError("Checkpoint is not committed/deployable in the source run")
    if not baseline and (checkpoint.step_index is None or checkpoint.step_index < 1):
        raise ValueError("Candidate checkpoint must contain at least one optimizer update")
    return checkpoint


def do_select(client: Client, *, checkpoint_id: str, digest: str) -> None:
    """Freeze candidate and exact runtime before any spec upload or paid game."""
    project = project_id(client)
    verified_checkpoint(client, project=project, training_id=PILOT_TRAINING_ID,
                        checkpoint_id=checkpoint_id)
    selected = {"training_id": PILOT_TRAINING_ID,
                "checkpoint_id": checkpoint_id, "runtime_digest": digest}
    state = read_state()
    if state.get("selection") is not None and state["selection"] != selected:
        raise RuntimeError("The gate already has a different frozen candidate")
    if state.get("operations") and state.get("selection") is None:
        raise RuntimeError("Gate cloud operations already exist without a candidate selection")
    if state.get("selection") is None:
        state["selection"] = selected
        write_state(state)
    print("Frozen decision-v11 candidate:", checkpoint_id,
          "runtime digest", digest, flush=True)


def uploaded_spec(client: Client, *, digest: str) -> tuple[str, str]:
    require_selection(digest=digest)
    bench_id = read_state().get("specs", {}).get(digest)
    if not bench_id:
        raise RuntimeError("Upload this exact gate runtime before any evaluation")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Gate spec {bench_id} is not ready")
    mapping, _, runtime_hash = task_map(client, bench_id)
    if len(mapping) != TEST_GAMES:
        raise RuntimeError("Gate spec does not expose all 800 paired tasks")
    return bench_id, runtime_hash


def do_upload(client: Client, links: PlatformLinks, *, wait_seconds: int) -> None:
    require_selection(digest=current_digest())
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-decision-game-v13-upload-") as directory:
        root = stage_runtime(directory)
        digest = runtime_digest(root)
        request = {"kind": "upload", "runtime_digest": digest, "project": project,
                   "spec_name": SPEC_NAME, "test_games": TEST_GAMES,
                   "opponent_deployment_id": DEFAULT_STEP49_DEPLOYMENT}
        key, record = reserve(request)
        if record.get("bench_id"):
            bench_id = record["bench_id"]
        else:
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                operation = start_push(client, build_spec(), agent_id=project,
                                       root=root, build_images=True,
                                       idempotency_key=record["idempotency_key"])
                update(key, operation_id=operation.id)
                print("Upload operation:", operation.id, flush=True)
            try:
                result = operation.result(timeout=wait_seconds)
            except TimeoutError:
                print("Gate spec upload still running:", operation.id, flush=True)
                return
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError(f"Upload finished without benchmark ID: {result.status}")
            update(key, bench_id=bench_id)
        state = read_state()
        state.setdefault("specs", {})[digest] = bench_id
        write_state(state)
        bench_id, runtime_hash = uploaded_spec(client, digest=digest)
        print("Ready gate spec:", bench_id, links.spec(project, bench_id),
              "runtime content hash", runtime_hash, flush=True)


def native_diagnostic(client: Client, diagnostic_id: str, *, seat: int) -> bool:
    status = client.diagnostics.get_status(diagnostic_id)
    if status.status != "completed":
        return False
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    if (report.failure or len(report.tasks or []) != 1 or
            report.tasks[0].status != "completed" or
            report.tasks[0].termination_reason != "ENV_DONE" or
            report.tasks[0].reward is None or not report.tasks[0].trajectory_id):
        return False
    opening_hash = verify_openings()[TEST_SEED_BASE]["state_sha256"]
    try:
        game = audit_reward(client, report.tasks[0], (TEST_SEED_BASE, seat), opening_hash)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
    # A malformed first action is itself ENV_DONE with reward zero. The paid
    # full-game gate should start only after a diagnostic exercised Game.play.
    return game["shots"] > 0


def diagnostic_request(digest: str, seat: int) -> dict:
    if seat not in (0, 1):
        raise ValueError("Diagnostic seat must be 0 or 1")
    return {"kind": "diagnostic", "runtime_digest": digest,
            "model": MODEL, "seat": seat, "episode_id": seat,
            "options": INFERENCE}


def do_diagnose(client: Client, *, digest: str, seat: int) -> None:
    require_selection(digest=digest)
    project = project_id(client)
    uploaded_spec(client, digest=digest)
    request = diagnostic_request(digest, seat)
    key, record = reserve(request)
    if record.get("diagnostic_id"):
        print("Existing gate diagnostic:", seat, record["diagnostic_id"], flush=True)
        return
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retrying")
    with tempfile.TemporaryDirectory(prefix="pool-decision-game-v13-diagnostic-") as directory:
        root = stage_runtime(directory)
        if runtime_digest(root) != digest:
            raise RuntimeError("Gate runtime changed between readiness check and diagnostic")
        task = task_spec(seat)
        task.runtime = DockerfileBuild("Dockerfile")
        update(key, submitted=True)
        try:
            receipt = start_task_diagnostic(client, task, agent_id=project,
                                            root=root, base_model_slug=MODEL,
                                            options=INFERENCE)
        except RateLimitError as exc:
            if "concurrency_limit_exceeded" in str(exc):
                update(key, submitted=False, last_error="concurrency_limit_exceeded")
            raise
        update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
        print("Gate diagnostic:", seat, receipt.benchmark_diagnostic_id, flush=True)


def require_diagnostics(client: Client, digest: str) -> None:
    records = read_state().get("operations", {})
    for seat in (0, 1):
        record = records.get(request_key(diagnostic_request(digest, seat)), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id or not native_diagnostic(client, diagnostic_id, seat=seat):
            raise RuntimeError(f"Need clean native gate diagnostic for actor seat {seat}")


def evaluation_request(*, role: str, bench_id: str, project: str,
                       checkpoint_id: str, selected_checkpoint_id: str) -> dict:
    if role not in {"baseline", "candidate"}:
        raise ValueError("Evaluation role must be baseline or candidate")
    if (not selected_checkpoint_id.startswith("cpt_") or
            selected_checkpoint_id == BASELINE_CHECKPOINT_ID or
            checkpoint_id != (BASELINE_CHECKPOINT_ID if role == "baseline"
                              else selected_checkpoint_id)):
        raise ValueError("Evaluation request differs from the frozen checkpoint pair")
    return {"kind": "eval", "role": role, "project": project, "bench_id": bench_id,
            "model": MODEL, "checkpoint_id": checkpoint_id,
            "selected_candidate_checkpoint_id": selected_checkpoint_id,
            "task_split": "test", "task_count": TEST_GAMES, "options": INFERENCE}


def start_eval(client: Client, links: PlatformLinks, request: dict) -> str:
    key, record = reserve(request)
    if record.get("run_id"):
        run_id = record["run_id"]
        print("Existing", request["role"], "evaluation:", run_id,
              links.evaluation(run_id), flush=True)
        return run_id
    receipt = client.evals.create(
        bench_id=request["bench_id"], base_model_slug=MODEL, task_split="test",
        parent_checkpoint_id=request["checkpoint_id"], options=INFERENCE,
        display_name=f"8-ball decision full-game gate v13 {request['role']} 800 games",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Gate", request["role"], "evaluation:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def do_baseline(client: Client, links: PlatformLinks, *, digest: str) -> None:
    selected = require_selection(digest=digest)
    project = project_id(client)
    bench_id, _ = uploaded_spec(client, digest=digest)
    require_diagnostics(client, digest)
    verified_checkpoint(client, project=project, training_id=STEP49_SOURCE_TRAINING_ID,
                        checkpoint_id=BASELINE_CHECKPOINT_ID, baseline=True)
    verified_checkpoint(client, project=project, training_id=selected["training_id"],
                        checkpoint_id=selected["checkpoint_id"])
    request = evaluation_request(role="baseline", bench_id=bench_id, project=project,
                                 checkpoint_id=BASELINE_CHECKPOINT_ID,
                                 selected_checkpoint_id=selected["checkpoint_id"])
    start_eval(client, links, request)


def verify_started_baseline(client: Client, run_id: str, *, project: str,
                            bench_id: str) -> None:
    """Verify the already-created control without waiting for 800 games."""
    run = client.evals.runs.retrieve(run_id)
    if (run.status not in {"pending", "registered", "running", "completed"} or
            run.agent_id != project or run.bench_id != bench_id or
            run.base_model_slug != MODEL or
            run.parent_checkpoint_id != BASELINE_CHECKPOINT_ID):
        raise RuntimeError("Detached candidate requires the exact live step-49 baseline")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != TEST_GAMES or
            selection.available_task_count != TEST_GAMES):
        raise RuntimeError("Detached baseline did not select all 800 paired test tasks")
    if run.options is None or any(
            getattr(run.options, name, None) != expected
            for name, expected in INFERENCE.items()):
        raise RuntimeError("Detached baseline inference options differ from the frozen protocol")


def do_candidate(client: Client, links: PlatformLinks, *, digest: str,
                 detached: bool = False) -> None:
    selected = require_selection(digest=digest)
    project = project_id(client)
    bench_id, _ = uploaded_spec(client, digest=digest)
    require_diagnostics(client, digest)
    verified_checkpoint(client, project=project, training_id=selected["training_id"],
                        checkpoint_id=selected["checkpoint_id"])
    baseline_request = evaluation_request(
        role="baseline", bench_id=bench_id, project=project,
        checkpoint_id=BASELINE_CHECKPOINT_ID,
        selected_checkpoint_id=selected["checkpoint_id"])
    baseline_record = read_state().get("operations", {}).get(request_key(baseline_request), {})
    baseline_id = baseline_record.get("run_id")
    if not baseline_id:
        raise RuntimeError("Run the exact step-49 gate baseline before candidate evaluation")
    if detached:
        verify_started_baseline(client, baseline_id, project=project, bench_id=bench_id)
    else:
        audited = read_run(client, baseline_id,
                           expected_bench_id=bench_id,
                           expected_checkpoint_id=BASELINE_CHECKPOINT_ID,
                           expected_training_id=BASELINE_TRAINING_ID)
        if audited.checkpoint_id != BASELINE_CHECKPOINT_ID or audited.bench_id != bench_id:
            raise RuntimeError("Gate baseline failed the exact native audit")
    request = evaluation_request(role="candidate", bench_id=bench_id, project=project,
                                 checkpoint_id=selected["checkpoint_id"],
                                 selected_checkpoint_id=selected["checkpoint_id"])
    start_eval(client, links, request)


def do_status(client: Client, links: PlatformLinks) -> None:
    state = read_state()
    if state.get("selection"):
        print("Preselected candidate:", state["selection"]["checkpoint_id"])
    if not state.get("operations"):
        print("No decision-game-v13 cloud operations recorded")
        return
    project = project_id(client)
    for digest, bench_id in state.get("specs", {}).items():
        ready = client.specs.retrieve_readiness(bench_id).ready
        print("Gate spec", digest[:12], bench_id, "ready", ready,
              links.spec(project, bench_id))
    for record in state["operations"].values():
        request = record["request"]
        if request["kind"] == "upload" and record.get("operation_id") and not record.get("bench_id"):
            operation_id = record["operation_id"]
            print("Upload", operation_id, client.specs.ingestion.retrieve(operation_id).status)
        elif request["kind"] == "diagnostic" and record.get("diagnostic_id"):
            diagnostic_id = record["diagnostic_id"]
            print("Diagnostic", request["seat"], diagnostic_id,
                  client.diagnostics.get_status(diagnostic_id).status)
        elif request["kind"] == "eval" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print(request["role"], run_id, run.status,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  links.evaluation(run_id))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=("plan", "select", "upload", "diagnose", "baseline",
                                            "candidate", "status"))
    result.add_argument("--checkpoint-id")
    result.add_argument("--seat", type=int, choices=(0, 1))
    result.add_argument("--wait-seconds", type=int, default=45)
    result.add_argument("--detached", action="store_true",
                        help="candidate only: submit after baseline creation without waiting for all games")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.detached and args.command != "candidate":
        parser().error("--detached is available only for candidate")
    if args.checkpoint_id and args.command != "select":
        parser().error("--checkpoint-id is available only for select")
    if args.command == "plan":
        manifest = build_spec()
        selected = read_state().get("selection")
        print(json.dumps({"organization": ORG, "project": PROJECT_NAME,
                          "model": MODEL, "spec": SPEC_NAME,
                          "test_games": len(manifest.tasks),
                          "opponent_deployment_id": DEFAULT_STEP49_DEPLOYMENT,
                          "baseline_training_id": STEP49_SOURCE_TRAINING_ID,
                          "baseline_checkpoint_id": BASELINE_CHECKPOINT_ID,
                          "pilot_training_id": PILOT_TRAINING_ID,
                          "selection": selected,
                          "runtime_digest": current_digest(),
                          "primary_gate": "400-rack cluster-bootstrap 95% win-rate lower bound > 0",
                          "inference_options": INFERENCE}, indent=2))
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        do_status(client, links)
        return
    if args.command == "select":
        if not args.checkpoint_id:
            parser().error("select requires --checkpoint-id")
        do_select(client, checkpoint_id=args.checkpoint_id, digest=current_digest())
        return
    if args.command == "upload":
        if not 1 <= args.wait_seconds <= 60:
            raise ValueError("--wait-seconds must be between 1 and 60")
        do_upload(client, links, wait_seconds=args.wait_seconds)
        return
    digest = current_digest()
    if args.command == "diagnose":
        if args.seat is None:
            raise ValueError("diagnose requires --seat 0 or --seat 1")
        do_diagnose(client, digest=digest, seat=args.seat)
    elif args.command == "baseline":
        do_baseline(client, links, digest=digest)
    else:
        do_candidate(client, links, digest=digest, detached=args.detached)


if __name__ == "__main__":
    main()
