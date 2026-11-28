"""Idempotent launcher for the 200-game evaluation-only varied-break holdout.

``plan`` is offline. ``upload``, ``diagnose``, ``baseline``, ``candidate``,
and ``status`` use the sf-hackathon Trajectory project. No command trains or
promotes a model. The candidate must already be selected in the sealed v10
final gate; this supplemental break gate cannot choose a checkpoint.

Suggested sequence after selecting ONE candidate on development games:
    uv run python -m break_gate_v11.run plan
    uv run python -m break_gate_v11.run upload
    uv run python -m break_gate_v11.run diagnose --seat 0
    uv run python -m break_gate_v11.run diagnose --seat 1
    uv run python -m break_gate_v11.run baseline --candidate-training-id trn_... --candidate-checkpoint-id cpt_...
    uv run python -m break_gate_v11.run candidate
    uv run python -m break_gate_v11.report evr_step49 evr_candidate --candidate-training-id trn_... --candidate-checkpoint-id cpt_...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, RateLimitError
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from break_gate_v11.packaging import stage_runtime
from break_gate_v11.report import (BASELINE_CHECKPOINT_ID, INFERENCE, MODEL, ORG,
                                   read_run, task_map)
from break_gate_v11.spec import (DEFAULT_STEP49_DEPLOYMENT, SPEC_NAME, TEST_GAMES,
                                 build_spec, task_spec)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-break-gate-v11-state.json"
V10_STATE = ROOT.parent / ".trajectory-final-gate-v10-state.json"
PROJECT_NAME = "eight-ball-shot-selection"
STEP49_SOURCE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def selected_by_final_gate() -> dict:
    if not V10_STATE.is_file():
        raise RuntimeError("Select the candidate in the sealed v10 final gate first")
    selected = json.loads(V10_STATE.read_text()).get("selection")
    if (not isinstance(selected, dict) or
            not isinstance(selected.get("training_id"), str) or
            not isinstance(selected.get("checkpoint_id"), str)):
        raise RuntimeError("The sealed v10 final gate has no frozen candidate")
    return selected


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
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-break-v11:" + key)),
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
    with tempfile.TemporaryDirectory(prefix="pool-break-v11-digest-") as directory:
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
    if not baseline and checkpoint_id == BASELINE_CHECKPOINT_ID:
        raise ValueError("Candidate must differ from the playable step-49 checkpoint")
    run = client.rl.runs.retrieve(training_id)
    if (run.agent_id != project or run.base_model_slug != MODEL or
            run.status not in {"running", "succeeded", "cancelled"}):
        raise ValueError("Source run has wrong project/model or no usable committed state")
    checkpoint = next((item for item in client.rl.checkpoints.list(training_id)
                       if item.checkpoint_id == checkpoint_id), None)
    if (checkpoint is None or checkpoint.training_run_id != training_id or
            checkpoint.base_model_slug != MODEL or not checkpoint.is_deployable):
        raise ValueError("Checkpoint is not committed/deployable in the source run")
    return checkpoint


def uploaded_spec(client: Client, *, digest: str) -> tuple[str, str]:
    bench_id = read_state().get("specs", {}).get(digest)
    if not bench_id:
        raise RuntimeError("Upload this exact break runtime before any evaluation")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Break spec {bench_id} is not ready")
    mapping, _, runtime_hash = task_map(client, bench_id)
    if len(mapping) != TEST_GAMES:
        raise RuntimeError("Break spec does not expose all 200 paired tasks")
    return bench_id, runtime_hash


def do_upload(client: Client, links: PlatformLinks, *, wait_seconds: int) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-break-v11-upload-") as directory:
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
                print("Break spec upload still running:", operation.id, flush=True)
                return
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError(f"Upload finished without benchmark ID: {result.status}")
            update(key, bench_id=bench_id)
        state = read_state()
        state.setdefault("specs", {})[digest] = bench_id
        write_state(state)
        bench_id, runtime_hash = uploaded_spec(client, digest=digest)
        print("Ready break spec:", bench_id, links.spec(project, bench_id),
              "runtime content hash", runtime_hash, flush=True)


def native_diagnostic(client: Client, diagnostic_id: str) -> bool:
    status = client.diagnostics.get_status(diagnostic_id)
    if status.status != "completed":
        return False
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    return (not report.failure and len(report.tasks or []) == 1 and
            report.tasks[0].status == "completed" and
            report.tasks[0].termination_reason == "ENV_DONE" and
            report.tasks[0].reward is not None)


def diagnostic_request(digest: str, seat: int) -> dict:
    if seat not in (0, 1):
        raise ValueError("Diagnostic seat must be 0 or 1")
    return {"kind": "diagnostic", "runtime_digest": digest,
            "model": MODEL, "seat": seat, "episode_id": seat,
            "options": INFERENCE}


def do_diagnose(client: Client, *, digest: str, seat: int) -> None:
    project = project_id(client)
    uploaded_spec(client, digest=digest)
    request = diagnostic_request(digest, seat)
    key, record = reserve(request)
    if record.get("diagnostic_id"):
        print("Existing break diagnostic:", seat, record["diagnostic_id"], flush=True)
        return
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retrying")
    with tempfile.TemporaryDirectory(prefix="pool-break-v11-diagnostic-") as directory:
        root = stage_runtime(directory)
        if runtime_digest(root) != digest:
            raise RuntimeError("Break runtime changed between readiness check and diagnostic")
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
        print("Break diagnostic:", seat, receipt.benchmark_diagnostic_id, flush=True)


def require_diagnostics(client: Client, digest: str) -> None:
    records = read_state().get("operations", {})
    for seat in (0, 1):
        record = records.get(request_key(diagnostic_request(digest, seat)), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id or not native_diagnostic(client, diagnostic_id):
            raise RuntimeError(f"Need clean native break diagnostic for actor seat {seat}")


def freeze_candidate(*, digest: str, bench_id: str, training_id: str,
                     checkpoint_id: str) -> dict:
    final_selection = selected_by_final_gate()
    if (final_selection["training_id"] != training_id or
            final_selection["checkpoint_id"] != checkpoint_id):
        raise RuntimeError("Varied-break candidate differs from the sealed v10 selection")
    selected = {"runtime_digest": digest, "bench_id": bench_id,
                "training_id": training_id, "checkpoint_id": checkpoint_id}
    state = read_state()
    if state.get("selection") is not None and state["selection"] != selected:
        raise RuntimeError("The break holdout already has a different preselected candidate")
    if state.get("selection") is None:
        state["selection"] = selected
        write_state(state)
    return selected


def evaluation_request(*, role: str, bench_id: str, project: str,
                       checkpoint_id: str, selected_checkpoint_id: str) -> dict:
    if role not in {"baseline", "candidate"}:
        raise ValueError("Evaluation role must be baseline or candidate")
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
        display_name=f"8-ball varied-break v11 {request['role']} 200 paired games",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Break", request["role"], "evaluation:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def do_baseline(client: Client, links: PlatformLinks, *, digest: str,
                candidate_training_id: str, candidate_checkpoint_id: str) -> None:
    project = project_id(client)
    bench_id, _ = uploaded_spec(client, digest=digest)
    require_diagnostics(client, digest)
    verified_checkpoint(client, project=project, training_id=STEP49_SOURCE_TRAINING_ID,
                        checkpoint_id=BASELINE_CHECKPOINT_ID, baseline=True)
    verified_checkpoint(client, project=project, training_id=candidate_training_id,
                        checkpoint_id=candidate_checkpoint_id)
    selected = freeze_candidate(digest=digest, bench_id=bench_id,
                                training_id=candidate_training_id,
                                checkpoint_id=candidate_checkpoint_id)
    request = evaluation_request(role="baseline", bench_id=bench_id, project=project,
                                 checkpoint_id=BASELINE_CHECKPOINT_ID,
                                 selected_checkpoint_id=selected["checkpoint_id"])
    start_eval(client, links, request)


def do_candidate(client: Client, links: PlatformLinks, *, digest: str) -> None:
    project = project_id(client)
    bench_id, _ = uploaded_spec(client, digest=digest)
    selected = read_state().get("selection")
    if not selected or selected["runtime_digest"] != digest or selected["bench_id"] != bench_id:
        raise RuntimeError("Preselect one candidate with the baseline command first")
    final_selection = selected_by_final_gate()
    if (selected["training_id"] != final_selection["training_id"] or
            selected["checkpoint_id"] != final_selection["checkpoint_id"]):
        raise RuntimeError("Varied-break candidate differs from the sealed v10 selection")
    verified_checkpoint(client, project=project, training_id=selected["training_id"],
                        checkpoint_id=selected["checkpoint_id"])
    baseline_request = evaluation_request(
        role="baseline", bench_id=bench_id, project=project,
        checkpoint_id=BASELINE_CHECKPOINT_ID,
        selected_checkpoint_id=selected["checkpoint_id"])
    baseline_record = read_state().get("operations", {}).get(request_key(baseline_request), {})
    baseline_id = baseline_record.get("run_id")
    if not baseline_id:
        raise RuntimeError("Run the exact step-49 break baseline before candidate evaluation")
    audited = read_run(client, baseline_id, expected_bench_id=bench_id,
                       expected_checkpoint_id=BASELINE_CHECKPOINT_ID,
                       expected_training_id=STEP49_SOURCE_TRAINING_ID)
    if audited.checkpoint_id != BASELINE_CHECKPOINT_ID or audited.bench_id != bench_id:
        raise RuntimeError("Break baseline failed the exact native gate")
    request = evaluation_request(role="candidate", bench_id=bench_id, project=project,
                                 checkpoint_id=selected["checkpoint_id"],
                                 selected_checkpoint_id=selected["checkpoint_id"])
    start_eval(client, links, request)


def do_status(client: Client, links: PlatformLinks) -> None:
    state = read_state()
    if not state.get("operations"):
        print("No break-v11 cloud operations recorded")
        return
    project = project_id(client)
    if state.get("selection"):
        print("Preselected candidate:", state["selection"]["checkpoint_id"])
    for digest, bench_id in state.get("specs", {}).items():
        ready = client.specs.retrieve_readiness(bench_id).ready
        print("Break spec", digest[:12], bench_id, "ready", ready,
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
    result.add_argument("command", choices=("plan", "upload", "diagnose", "baseline",
                                            "candidate", "status"))
    result.add_argument("--seat", type=int, choices=(0, 1))
    result.add_argument("--candidate-training-id")
    result.add_argument("--candidate-checkpoint-id")
    result.add_argument("--wait-seconds", type=int, default=45)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.command == "plan":
        manifest = build_spec()
        print(json.dumps({"organization": ORG, "project": PROJECT_NAME,
                          "model": MODEL, "spec": SPEC_NAME,
                          "test_games": len(manifest.tasks),
                          "opponent_deployment_id": DEFAULT_STEP49_DEPLOYMENT,
                          "baseline_training_id": STEP49_SOURCE_TRAINING_ID,
                          "baseline_checkpoint_id": BASELINE_CHECKPOINT_ID,
                          "runtime_digest": current_digest(),
                          "inference_options": INFERENCE}, indent=2))
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        do_status(client, links)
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
        if not args.candidate_training_id or not args.candidate_checkpoint_id:
            raise ValueError("baseline requires both candidate training and checkpoint IDs")
        do_baseline(client, links, digest=digest,
                    candidate_training_id=args.candidate_training_id,
                    candidate_checkpoint_id=args.candidate_checkpoint_id)
    else:
        do_candidate(client, links, digest=digest)


if __name__ == "__main__":
    main()
