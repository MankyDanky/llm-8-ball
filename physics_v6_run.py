"""Upload, evaluate, and train the stratified v6 8-ball shot curriculum.

Every remote mutation is recorded before submission with a stable idempotency
key, so restarting this command after a laptop disconnect reuses the same job.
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

from physics_v6.packaging import stage_runtime
from physics_v6.spec import build_spec, task_spec
from physics_v6.tasks import TEST_TARGETS, TRAIN_TARGETS


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-physics-v6-state.json"
ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
TRAIN_COUNT = sum(TRAIN_TARGETS.values())
TEST_COUNT = sum(TEST_TARGETS.values())


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


def reserve(request: dict) -> tuple[str, dict]:
    key = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    value = state()
    if key not in value["operations"]:
        value["operations"][key] = {
            "request": request,
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-v6:" + key)),
        }
        write_state(value)
    return key, value["operations"][key]


def update(key: str, **fields: object) -> None:
    value = state()
    value["operations"][key].update(fields)
    write_state(value)


def checked_client() -> tuple[Client, PlatformLinks, str]:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}; got {organization}")
    matches = [item for item in client.projects.list(search=PROJECT).items if item.name == PROJECT]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one Trajectory project named {PROJECT}")
    return client, PlatformLinks.from_client(client), matches[0].agent_id


def runtime_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            digest.update(relative.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def spec_id(digest: str) -> str:
    result = state()["specs"].get(digest)
    if not result:
        raise RuntimeError("This v6 runtime is not uploaded; run upload")
    return result


def options(*, training: bool = False) -> dict:
    return {
        "reasoning_effort": "off",
        "temperature": 1.0 if training else 0.0,
        "max_output_tokens_per_turn": 1024,
        "max_output_tokens_per_trajectory": 1280,
    }


def upload(client: Client, links: PlatformLinks, project: str, root: Path, digest: str) -> None:
    request = {"kind": "upload", "project": project, "runtime_hash": digest,
               "train": TRAIN_COUNT, "test": TEST_COUNT}
    key, record = reserve(request)
    if record.get("bench_id"):
        bench = record["bench_id"]
        print("Existing spec:", bench, links.spec(project, bench), flush=True)
    else:
        if record.get("operation_id"):
            operation = get_operation(client, record["operation_id"])
        else:
            operation = start_push(client, build_spec(), agent_id=project, root=root,
                                   build_images=True, idempotency_key=record["idempotency_key"])
            update(key, operation_id=operation.id)
            print("Upload operation:", operation.id, flush=True)
        result = operation.result(timeout=45 * 60)
        bench = result.status.bench_id
        if not bench:
            raise RuntimeError(f"Upload finished without a spec: {result.status}")
        update(key, bench_id=bench)
        value = state()
        value["specs"][digest] = bench
        write_state(value)
        print("Spec:", bench, links.spec(project, bench), flush=True)
    readiness = client.specs.retrieve_readiness(bench)
    if not readiness.ready:
        raise RuntimeError(f"Spec is not ready: {readiness}")
    if client.specs.tasks.count(bench, split="train").task_count != TRAIN_COUNT:
        raise RuntimeError("Uploaded training split count differs")
    if client.specs.tasks.count(bench, split="test").task_count != TEST_COUNT:
        raise RuntimeError("Uploaded test split count differs")


def diagnose(client: Client, links: PlatformLinks, project: str, root: Path,
             digest: str, args: argparse.Namespace) -> None:
    if args.task_id < 0 or args.task_id >= (TRAIN_COUNT if args.split == "train" else TEST_COUNT):
        raise ValueError("Task ID outside v6 split")
    request = {"kind": "diagnostic", "runtime_hash": digest, "split": args.split,
               "task_id": args.task_id, "model": MODEL, "options": options()}
    key, record = reserve(request)
    if record.get("diagnostic_id"):
        print("Existing diagnostic:", record["diagnostic_id"], flush=True)
        return
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt was lost; inspect dashboard before retrying")
    update(key, submitted=True)
    receipt = start_task_diagnostic(
        client, task_spec(args.task_id, args.split, with_runtime=True),
        agent_id=project, root=root, base_model_slug=MODEL, options=options())
    update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
    print("Diagnostic:", receipt.benchmark_diagnostic_id, flush=True)


def evaluate(client: Client, links: PlatformLinks, bench: str,
             args: argparse.Namespace) -> None:
    request = {"kind": "eval", "bench_id": bench, "model": MODEL,
               "checkpoint": args.checkpoint_id, "options": options(),
               "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing evaluation:", record["run_id"], links.evaluation(record["run_id"]), flush=True)
        return
    kwargs = {
        "bench_id": bench, "base_model_slug": MODEL, "options": options(),
        "display_name": f"8-ball v6 {args.label} 1200-shot held-out evaluation",
        "idempotency_key": record["idempotency_key"],
    }
    if args.checkpoint_id:
        kwargs["parent_checkpoint_id"] = args.checkpoint_id
    receipt = client.evals.create(**kwargs)
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id, links.evaluation(receipt.eval_run_id), flush=True)


def train(client: Client, links: PlatformLinks, bench: str,
          args: argparse.Namespace) -> None:
    if not args.checkpoint_id or not args.source_training_id:
        raise ValueError("Training requires an explicit checkpoint and source training run")
    source = client.rl.runs.retrieve(args.source_training_id)
    if source.base_model_slug != MODEL:
        raise ValueError("Source training run used a different model")
    checkpoint = next((item for item in client.rl.checkpoints.list(args.source_training_id)
                       if item.checkpoint_id == args.checkpoint_id), None)
    if checkpoint is None or not checkpoint.is_deployable:
        raise ValueError("Source checkpoint must be committed and deployable")
    if not (args.steps > 0 and args.batch_size > 0 and args.group_size >= 2):
        raise ValueError("Positive steps/batch and group size >=2 required")
    if args.max_concurrent <= args.batch_size * args.group_size:
        raise ValueError("Concurrency must exceed batch_size × group_size")
    training_options = {
        **options(training=True),
        "algorithm": "gspo",
        "num_steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_concurrent_trajectories": args.max_concurrent,
        "learning_rate": args.learning_rate,
        "lr_warmup_steps": args.warmup_steps,
        "lr_hold_steps": args.hold_steps,
        "val_interval_steps": args.val_interval,
        "val_num_tasks": args.val_tasks,
        "val_temperature": 0.0,
        "val_max_output_tokens_per_turn": 1024,
        "val_max_output_tokens_per_trajectory": 1280,
        "load_weights_only": True,
    }
    request = {"kind": "train", "bench_id": bench, "model": MODEL,
               "source_training_id": args.source_training_id,
               "parent_checkpoint_id": args.checkpoint_id,
               "options": training_options, "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing training:", record["run_id"], links.training(record["run_id"]), flush=True)
        return
    receipt = client.rl.train(
        bench_id=bench, base_model_slug=MODEL, parent_checkpoint_id=args.checkpoint_id,
        options=training_options,
        display_name=f"8-ball v6 strategic shot curriculum {args.steps} steps",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id, links.training(receipt.training_run_id), flush=True)


def status(client: Client, links: PlatformLinks) -> None:
    for record in state()["operations"].values():
        request = record["request"]
        if request["kind"] == "train" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), flush=True)
        elif request["kind"] == "eval" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            print("Evaluation", run_id, run.status, run.reward_mean,
                  "remaining", progress.remaining_rollouts, links.evaluation(run_id), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("upload", "diagnose", "eval", "train", "status"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--source-training-id")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--hold-steps", type=int, default=25)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=64)
    parser.add_argument("--replicate", default="primary")
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()
    client, links, project = checked_client()
    if args.command == "status":
        status(client, links)
        return
    with tempfile.TemporaryDirectory(prefix="pool-v6-") as directory:
        root = stage_runtime(directory)
        digest = runtime_hash(root)
        if args.command == "upload":
            upload(client, links, project, root, digest)
        elif args.command == "diagnose":
            diagnose(client, links, project, root, digest, args)
        elif args.command == "eval":
            evaluate(client, links, spec_id(digest), args)
        elif args.command == "train":
            train(client, links, spec_id(digest), args)


if __name__ == "__main__":
    main()
