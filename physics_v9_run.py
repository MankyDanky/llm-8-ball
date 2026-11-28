"""Idempotent Trajectory launcher for guarded strategic-shot training.

Examples:
    uv run python physics_v9_run.py plan
    uv run python physics_v9_run.py diagnose --split train --task-id 0
    uv run python physics_v9_run.py diagnose --split test --task-id 0
    uv run python physics_v9_run.py upload
    uv run python physics_v9_run.py eval --source-training-id trn_... --checkpoint-id cpt_...
    uv run python physics_v9_run.py eval --source-training-id trn_... --checkpoint-id cpt_... \
        --existing-bench-id bm_... --expected-runtime-id rt_...
    uv run python physics_v9_run.py train --source-training-id trn_... --checkpoint-id cpt_... --steps 25 --learning-rate 3e-5
    uv run python physics_v9_run.py status

The launcher never modifies prior manifests. An upload is keyed to the complete
staged runtime hash. Evaluation covers all 1,200 new held-out strategic shots
at temperature zero. Training starts a fresh optimizer from verified 35B
checkpoint weights after a complete same-spec baseline and two diagnostics.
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
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from physics_v9.packaging import stage_runtime
from physics_v9.spec import SPEC_NAME, TEST_COUNT, TRAIN_COUNT, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-physics-v9-state.json"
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
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-v9:" + key)),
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
        raise ValueError("v9 pilot supports the listed trainable Qwen models only")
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
    with tempfile.TemporaryDirectory(prefix="pool-v9-digest-") as temporary:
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
        raise RuntimeError("This exact v9 runtime is not uploaded; run upload first")
    readiness = client.specs.retrieve_readiness(bench_id)
    if not readiness.ready:
        raise RuntimeError(f"Uploaded v9 spec {bench_id} is not ready: {readiness}")
    return bench_id


def existing_test_spec(client: Client, bench_id: str, runtime_id: str) -> str:
    """Select a previously uploaded, frozen v9 test spec for evaluation only."""
    if not bench_id or not runtime_id:
        raise ValueError("Pass both --existing-bench-id and --expected-runtime-id")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Existing v9 spec {bench_id} is not ready")
    from physics_v9_audit import task_map
    _, actual_runtime_id = task_map(client, bench_id)
    if actual_runtime_id != runtime_id:
        raise RuntimeError(
            f"Existing v9 test runtime {actual_runtime_id} differs from {runtime_id}"
        )
    return bench_id


def verify_checkpoint(client: Client, training_id: str, checkpoint_id: str,
                      model: str) -> object:
    if not training_id or not checkpoint_id:
        raise ValueError("Pass both --source-training-id and --checkpoint-id")
    run = client.rl.runs.retrieve(training_id)
    if run.base_model_slug != model or run.agent_id != project_id(client):
        raise ValueError("Source run model or project does not match the v9 request")
    for checkpoint in client.rl.checkpoints.list(training_id):
        if checkpoint.checkpoint_id == checkpoint_id:
            if not checkpoint.is_deployable or checkpoint.base_model_slug != model:
                raise ValueError("Source checkpoint is not deployable for this model")
            return checkpoint
    raise ValueError("Checkpoint is not owned by the specified source training run")


def upload(client: Client, links: PlatformLinks, wait_seconds: int) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-v9-upload-") as temporary:
        root = stage_runtime(temporary)
        digest = runtime_digest(root)
        request = {"kind": "upload", "runtime_digest": digest,
                   "project_id": project, "spec_name": SPEC_NAME}
        key, record = reserve(request)
        if record.get("bench_id"):
            bench_id = record["bench_id"]
            data = read_state()
            data.setdefault("specs", {})[digest] = bench_id
            write_state(data)
            uploaded_spec(client, digest)
            print("Existing v9 spec:", bench_id,
                  links.spec(project, bench_id))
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
        print("v9 spec:", bench_id, links.spec(project, bench_id), flush=True)
        uploaded_spec(client, digest)


def diagnose(client: Client, args: argparse.Namespace) -> None:
    model = model_slug(args.model)
    with tempfile.TemporaryDirectory(prefix="pool-v9-diagnostic-") as temporary:
        root = stage_runtime(temporary)
        digest = runtime_digest(root)
        request = {"kind": "diagnose", "runtime_digest": digest,
                   "model": model, "split": args.split, "task_id": args.task_id,
                   "options": generation_options()}
        key, record = reserve(request)
        if record.get("diagnostic_id"):
            print("Existing diagnostic:", record["diagnostic_id"])
            return
        if record.get("submitted"):
            raise RuntimeError(
                "Diagnostic receipt may be lost; inspect Trajectory before retrying"
            )
        task = task_spec(args.task_id, args.split, with_runtime=True)
        # start_task_diagnostic has no idempotency key. Hold an ambiguous
        # submission for manual reconciliation instead of duplicating spend.
        update(key, submitted=True)
        try:
            receipt = start_task_diagnostic(
                client, task, agent_id=project_id(client), root=root,
                base_model_slug=model, options=request["options"],
            )
        except RateLimitError as exc:
            if "concurrency_limit_exceeded" in str(exc):
                update(key, submitted=False, last_error="concurrency_limit_exceeded")
            raise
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
        display_name=f"8-ball v9 {model.split('/')[-1]} full 1200-shot checkpoint test",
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
        raise RuntimeError("Evaluate this exact checkpoint on all 1200 v9 held-out shots first")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.status != "completed" or not live or live.scored_rollouts != TEST_COUNT or
            live.failed_rollouts or progress.remaining_rollouts):
        raise RuntimeError(f"V9 checkpoint evaluation {run_id} is not cleanly complete")
    # Aggregate progress alone cannot prove that all distinct held-out tasks
    # received the native harness grade. Audit every trajectory before spend.
    from physics_v9_audit import read_run
    read_run(
        client, run_id, expected_bench_id=bench_id,
        expected_checkpoint_id=checkpoint_id,
        expected_project_id=project_id(client), expected_model=model,
        expected_options=generation_options(),
    )
    return run_id


def require_diagnostics(client: Client, digest: str, model: str) -> None:
    for split in ("train", "test"):
        request = {"kind": "diagnose", "runtime_digest": digest,
                   "model": model, "split": split, "task_id": 0,
                   "options": generation_options()}
        record = read_state().get("operations", {}).get(request_key(request), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id:
            raise RuntimeError(f"Run diagnostic for {split} task 0 before v9 training")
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
    if not 1e-8 <= args.learning_rate <= 1e-2:
        raise ValueError("Learning rate must be within Trajectory's supported bounds")
    if args.warmup_steps < 0 or args.hold_steps < 0 or not 0 <= args.min_ratio <= 1:
        raise ValueError("Invalid learning-rate schedule")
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
        "learning_rate": args.learning_rate,
        "lr_warmup_steps": args.warmup_steps,
        "lr_hold_steps": args.hold_steps,
        "lr_min_ratio": args.min_ratio,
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
        display_name=f"8-ball v9 {model.split('/')[-1]} strategic shots ({args.steps} steps)",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)
    return receipt.training_run_id


def status(client: Client, links: PlatformLinks) -> None:
    data = read_state()
    if not data.get("operations"):
        print("No v9 Trajectory operations recorded.")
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
    parser.add_argument("--existing-bench-id",
                        help="Reuse an immutable v9 test benchmark for eval only")
    parser.add_argument("--expected-runtime-id",
                        help="Frozen test runtime ID from the native baseline report")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--hold-steps", type=int, default=25)
    parser.add_argument("--min-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=32)
    parser.add_argument("--wait-seconds", type=int, default=45)
    parser.add_argument("--replicate", default="primary")
    args = parser.parse_args()
    if args.existing_bench_id or args.expected_runtime_id:
        if args.command != "eval" or not args.existing_bench_id or not args.expected_runtime_id:
            parser.error("--existing-bench-id and --expected-runtime-id are required together for eval only")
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
        bench_id = (existing_test_spec(client, args.existing_bench_id,
                                       args.expected_runtime_id)
                    if args.existing_bench_id else uploaded_spec(client, digest))
        if args.command == "eval":
            if args.existing_bench_id:
                from sft_promotion_budget import check_budget
                print("SFT promotion cost gate:", json.dumps(check_budget(
                    client, "shot", args.source_training_id, args.checkpoint_id),
                    sort_keys=True), flush=True)
            evaluate(client, links, args, bench_id)
        else:
            train(client, links, args, bench_id, digest)


if __name__ == "__main__":
    main()
