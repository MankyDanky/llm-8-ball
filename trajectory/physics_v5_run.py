"""Idempotent Trajectory launcher for the isolated v5 shot observation A/B.

Examples:
    uv run python physics_v5_run.py plan
    uv run python physics_v5_run.py diagnose --split train --task-id 0
    uv run python physics_v5_run.py diagnose --split test --task-id 0
    uv run python physics_v5_run.py upload
    uv run python physics_v5_run.py eval --source-training-id trn_... --checkpoint-id cpt_...
    uv run python physics_v5_run.py train --source-training-id trn_... --checkpoint-id cpt_... --steps 25
    uv run python physics_v5_run.py status

The launcher never modifies the v3/v4 manifests. An upload is keyed to the
complete staged runtime hash. Evaluation always covers the exact 300 v4 test
states at temperature zero; training starts a fresh optimizer from verified
checkpoint weights after a complete v5 checkpoint evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from physics_v5.packaging import stage_runtime
from physics_v5.spec import SPEC_NAME, TEST_COUNT, TRAIN_COUNT, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-physics-v5-state.json"
ORG_KEY = "sf-hackathon"
PROJECT_NAME = "eight-ball-shot-selection"
MODELS = {
    "35b": "Qwen/Qwen3.6-35B-A3B",
    "27b": "Qwen/Qwen3.8-27B",
    "4b": "Qwen/Qwen3.5-4B",
}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(data: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def request_key(request: dict) -> str:
    packed = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    data = read_state()
    key = request_key(request)
    operations = data.setdefault("operations", {})
    if key not in operations:
        operations[key] = {
            "request": request,
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-v5:" + key)),
        }
        write_state(data)
    return key, operations[key]


def update(key: str, **fields: object) -> None:
    data = read_state()
    data["operations"][key].update(fields)
    write_state(data)


def model_slug(alias: str) -> str:
    model = MODELS.get(alias, alias)
    if model not in MODELS.values():
        raise ValueError("v5 pilot supports the listed trainable Qwen models only")
    return model


def checked_client() -> Client:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {organization}")
    return client


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT_NAME).items
               if item.name == PROJECT_NAME]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one project named {PROJECT_NAME}; found {len(matches)}")
    return matches[0].agent_id


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def current_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v5-digest-") as temporary:
        return runtime_digest(stage_runtime(temporary))


def generation_options(*, training: bool = False, temperature: float | None = None) -> dict:
    if temperature is None:
        temperature = 1.0 if training else 0.0
    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    return {
        "reasoning_effort": "off",
        "temperature": temperature,
        "max_output_tokens_per_turn": 1024,
        "max_output_tokens_per_trajectory": 1280,
    }


def uploaded_spec(client: Client, digest: str) -> str:
    bench_id = read_state().get("specs", {}).get(digest)
    if not bench_id:
        raise RuntimeError("This exact v5 runtime is not uploaded; run upload first")
    readiness = client.specs.retrieve_readiness(bench_id)
    if not readiness.ready:
        raise RuntimeError(f"Uploaded v5 spec {bench_id} is not ready: {readiness}")
    return bench_id


def verify_checkpoint(client: Client, training_id: str, checkpoint_id: str,
                      model: str) -> object:
    if not training_id or not checkpoint_id:
        raise ValueError("Pass both --source-training-id and --checkpoint-id")
    run = client.rl.runs.retrieve(training_id)
    if run.base_model_slug != model or run.agent_id != project_id(client):
        raise ValueError("Source run model or project does not match the v5 request")
    for checkpoint in client.rl.checkpoints.list(training_id):
        if checkpoint.checkpoint_id == checkpoint_id:
            if not checkpoint.is_deployable or checkpoint.base_model_slug != model:
                raise ValueError("Source checkpoint is not deployable for this model")
            return checkpoint
    raise ValueError("Checkpoint is not owned by the specified source training run")


def upload(client: Client, links: PlatformLinks, wait_seconds: int) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-v5-upload-") as temporary:
        root = stage_runtime(temporary)
        digest = runtime_digest(root)
        request = {"kind": "upload", "runtime_digest": digest,
                   "project_id": project, "spec_name": SPEC_NAME}
        key, record = reserve(request)
        if record.get("bench_id"):
            print("Existing v5 spec:", record["bench_id"],
                  links.spec(project, record["bench_id"]))
            return
        if record.get("operation_id"):
            operation = get_operation(client, record["operation_id"])
        else:
            operation = start_push(
                client, build_spec(), agent_id=project, root=root,
                build_images=True, idempotency_key=record["idempotency_key"],
            )
            update(key, operation_id=operation.id)
            print("Upload operation:", operation.id, flush=True)
        try:
            result = operation.result(timeout=wait_seconds)
        except TimeoutError:
            print("Upload still running:", operation.id,
                  "(rerun upload or status to reconnect)", flush=True)
            return
        bench_id = result.status.bench_id
        if not bench_id:
            raise RuntimeError(f"Upload ended without a benchmark ID: {result.status}")
        update(key, bench_id=bench_id)
        data = read_state()
        data.setdefault("specs", {})[digest] = bench_id
        write_state(data)
        print("v5 spec:", bench_id, links.spec(project, bench_id), flush=True)
        uploaded_spec(client, digest)


def diagnose(client: Client, args: argparse.Namespace) -> None:
    model = model_slug(args.model)
    with tempfile.TemporaryDirectory(prefix="pool-v5-diagnostic-") as temporary:
        root = stage_runtime(temporary)
        digest = runtime_digest(root)
        request = {"kind": "diagnose", "runtime_digest": digest,
                   "model": model, "split": args.split, "task_id": args.task_id,
                   "options": generation_options()}
        key, record = reserve(request)
        if record.get("diagnostic_id"):
            print("Existing diagnostic:", record["diagnostic_id"])
            return
        task = task_spec(args.task_id, args.split, with_runtime=True)
        receipt = start_task_diagnostic(
            client, task, agent_id=project_id(client), root=root,
            base_model_slug=model, options=request["options"],
        )
        update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
        print("Diagnostic submitted:", receipt.benchmark_diagnostic_id, flush=True)


def evaluate(client: Client, links: PlatformLinks, args: argparse.Namespace,
             bench_id: str) -> str:
    model = model_slug(args.model)
    verify_checkpoint(client, args.source_training_id, args.checkpoint_id, model)
    options = generation_options()  # fixed zero-temperature A/B settings
    request = {"kind": "eval", "bench_id": bench_id, "model": model,
               "checkpoint_id": args.checkpoint_id, "task_split": "test",
               "task_count": TEST_COUNT, "options": options,
               "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing evaluation:", record["run_id"],
              links.evaluation(record["run_id"]))
        return record["run_id"]
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=model, task_split="test",
        parent_checkpoint_id=args.checkpoint_id, options=options,
        display_name=f"8-ball v5 {model.split('/')[-1]} full 300-shot prompt A/B",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def require_complete_evaluation(client: Client, bench_id: str, model: str,
                                checkpoint_id: str) -> str:
    request = {"kind": "eval", "bench_id": bench_id, "model": model,
               "checkpoint_id": checkpoint_id, "task_split": "test",
               "task_count": TEST_COUNT, "options": generation_options(),
               "replicate": "primary"}
    record = read_state().get("operations", {}).get(request_key(request), {})
    run_id = record.get("run_id")
    if not run_id:
        raise RuntimeError("Evaluate this exact checkpoint on all 300 v5 held-out shots first")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.status != "completed" or not live or live.scored_rollouts != TEST_COUNT or
            live.failed_rollouts or progress.remaining_rollouts):
        raise RuntimeError(f"V5 checkpoint evaluation {run_id} is not cleanly complete")
    return run_id


def require_diagnostics(client: Client, digest: str, model: str) -> None:
    for split in ("train", "test"):
        request = {"kind": "diagnose", "runtime_digest": digest,
                   "model": model, "split": split, "task_id": 0,
                   "options": generation_options()}
        record = read_state().get("operations", {}).get(request_key(request), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id:
            raise RuntimeError(f"Run diagnostic for {split} task 0 before v5 training")
        status = client.diagnostics.get_status(diagnostic_id)
        if status.status != "completed":
            raise RuntimeError(f"Diagnostic {diagnostic_id} is {status.status}")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if (report.failure or not report.tasks or
                any(task.status != "completed" or task.termination_reason != "ENV_DONE" or
                    task.reward is None for task in report.tasks)):
            raise RuntimeError(f"Diagnostic {diagnostic_id} has no clean native grade")


def train(client: Client, links: PlatformLinks, args: argparse.Namespace,
          bench_id: str, digest: str) -> str:
    model = model_slug(args.model)
    if not args.steps or args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.batch_size < 1 or args.group_size < 2:
        raise ValueError("GSPO needs batch-size >=1 and group-size >=2")
    if args.val_interval < 0 or args.val_tasks < 1:
        raise ValueError("Validation interval/count must be nonnegative/positive")
    checkpoint = verify_checkpoint(client, args.source_training_id,
                                   args.checkpoint_id, model)
    require_diagnostics(client, digest, model)
    require_complete_evaluation(client, bench_id, model, checkpoint.checkpoint_id)
    concurrency = args.max_concurrent or max(args.batch_size * args.group_size + 1,
                                             args.batch_size * args.group_size * 3 // 2)
    if concurrency <= args.batch_size * args.group_size:
        raise ValueError("Concurrency must exceed batch-size × group-size")
    eval_options = generation_options()
    options = {
        **generation_options(training=True),
        "algorithm": "gspo",
        "num_steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_concurrent_trajectories": concurrency,
        "val_interval_steps": args.val_interval,
        "val_num_tasks": args.val_tasks,
        "val_temperature": 0.0,
        "val_max_output_tokens_per_turn": eval_options["max_output_tokens_per_turn"],
        "val_max_output_tokens_per_trajectory": eval_options["max_output_tokens_per_trajectory"],
        "load_weights_only": True,
    }
    request = {"kind": "train", "bench_id": bench_id, "model": model,
               "source_training_id": args.source_training_id,
               "checkpoint_id": args.checkpoint_id, "options": options,
               "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing training:", record["run_id"],
              links.training(record["run_id"]))
        return record["run_id"]
    receipt = client.rl.train(
        bench_id=bench_id, base_model_slug=model,
        parent_checkpoint_id=args.checkpoint_id, options=options,
        display_name=f"8-ball v5 {model.split('/')[-1]} prompt pilot ({args.steps} steps)",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)
    return receipt.training_run_id


def status(client: Client, links: PlatformLinks) -> None:
    data = read_state()
    if not data.get("operations"):
        print("No v5 Trajectory operations recorded.")
        return
    project = project_id(client)
    for digest, bench_id in data.get("specs", {}).items():
        readiness = client.specs.retrieve_readiness(bench_id)
        print("Spec", digest[:12], bench_id, "ready", readiness.ready,
              links.spec(project, bench_id))
    for entry in data["operations"].values():
        request = entry["request"]
        kind = request["kind"]
        if kind == "upload" and entry.get("operation_id") and not entry.get("bench_id"):
            upload_status = client.specs.ingestion.retrieve(entry["operation_id"])
            print("Upload", entry["operation_id"], upload_status.status)
        elif kind == "diagnose" and entry.get("diagnostic_id"):
            diagnostic_id = entry["diagnostic_id"]
            diagnostic = client.diagnostics.get_status(diagnostic_id)
            print("Diagnostic", diagnostic_id, request["split"], request["task_id"],
                  diagnostic.status)
        elif kind == "eval" and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print("Evaluation", run_id, run.status, "mean", run.reward_mean,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  "remaining", progress.remaining_rollouts, links.evaluation(run_id))
        elif kind == "train" and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, run.status,
                  f"{progress.completed_steps}/{progress.total_steps}",
                  links.training(run_id), "failure", run.failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "diagnose", "upload", "eval", "train", "status"))
    parser.add_argument("--model", default="35b", help="35b, 27b, or 4b")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--source-training-id")
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=32)
    parser.add_argument("--wait-seconds", type=int, default=45)
    parser.add_argument("--replicate", default="primary")
    args = parser.parse_args()
    if args.command == "plan":
        print("Spec:", SPEC_NAME, "train", TRAIN_COUNT, "test", TEST_COUNT,
              "runtime SHA256", current_digest())
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        status(client, links)
    elif args.command == "upload":
        if not 0 < args.wait_seconds <= 60:
            raise ValueError("--wait-seconds must be 1..60")
        upload(client, links, args.wait_seconds)
    elif args.command == "diagnose":
        diagnose(client, args)
    else:
        digest = current_digest()
        bench_id = uploaded_spec(client, digest)
        if args.command == "eval":
            evaluate(client, links, args, bench_id)
        else:
            train(client, links, args, bench_id, digest)


if __name__ == "__main__":
    main()
