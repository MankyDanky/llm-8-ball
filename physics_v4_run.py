"""Manage the expanded-state v4 8-ball Trajectory spec and staged Qwen training.

Examples:
    uv run python physics_v4_run.py models
    uv run python physics_v4_run.py diagnose --model 35b --task-id 0
    uv run python physics_v4_run.py upload
    uv run python physics_v4_run.py baseline --model 35b
    uv run python physics_v4_run.py train --model 35b --steps 250
    uv run python physics_v4_run.py checkpoint-eval --model 35b
    uv run python physics_v4_run.py train --model 35b --steps 250 --resume-from trn_...
    uv run python physics_v4_run.py train --model 35b --steps 250 --resume-from trn_V3 --weights-only
    uv run python physics_v4_run.py train --model 27b --steps 3000 --parent-checkpoint-id CHECKPOINT_ID --weights-only

Each launch records a deterministic idempotency key before calling Trajectory. Repeating
the same command and settings retrieves its existing run; use --replicate to request an
independent run deliberately. Uploads are keyed to the complete runtime content hash.
V4 retains v3 prompts, controls, physics, reward and all 300 test positions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, TaskSpec
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "physics_v4"
STATE = ROOT / ".trajectory-physics-v4-state.json"
PROJECT_NAME = "eight-ball-shot-selection"
SPEC_NAME = "eight-ball-physics-v4"
ORG_KEY = "sf-hackathon"
MODEL_ALIASES = {
    "4b": "Qwen/Qwen3.5-4B",
    "35b": "Qwen/Qwen3.6-35B-A3B",
    "27b": "Qwen/Qwen3.8-27B",
    "claude": "anthropic/claude-sonnet-5.5",
    "gpt": "openai/gpt-6.1-sol",
}
TRAINABLE_QWEN = {MODEL_ALIASES[k] for k in ("4b", "35b", "27b")}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(data: dict) -> None:
    """Atomic replace keeps IDs usable after a local interruption."""
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def identity_key(request: dict) -> str:
    packed = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    """Persist the request and stable API key before an expensive launch."""
    data = read_state()
    key = identity_key(request)
    if key not in data.setdefault("operations", {}):
        data["operations"][key] = {
            "request": request,
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-v4:" + key)),
        }
        write_state(data)
    return key, data["operations"][key]


def update(key: str, **fields: object) -> dict:
    data = read_state()
    entry = data["operations"][key]
    entry.update(fields)
    write_state(data)
    return entry


def model_slug(value: str) -> str:
    return MODEL_ALIASES.get(value, value)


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
        raise RuntimeError(f"Expected one Trajectory project named {PROJECT_NAME}; found {len(matches)}")
    return matches[0].agent_id


def stage_runtime() -> None:
    """Build the v4 data wrapper and frozen v3 shot implementation together."""
    if not RUNTIME.is_dir():
        raise RuntimeError(f"Missing {RUNTIME}; create the v4 harness and tasks first")
    required_v4 = ("__init__.py", "harness.py", "tasks.py", "tasks.jsonl",
                   "tasks.index.json")
    for name in ("Dockerfile", *required_v4):
        if not (RUNTIME / name).is_file():
            raise RuntimeError(f"Missing required v4 runtime file: {RUNTIME / name}")
    staged = {
        "physics_v4": [(RUNTIME / name, name) for name in required_v4],
        "physics_v3": [(ROOT / "physics_v3" / name, name)
                       for name in ("__init__.py", "harness.py", "planner.py",
                                    "prompt.py", "reward.py", "schema.py", "tasks.py")],
        "physics_v2": [(ROOT / "physics_v2" / name, name)
                       for name in ("engine.py", "generate.py")],
        "play": [(ROOT / "play" / "server.py", "server.py")],
    }
    for package, files in staged.items():
        target_dir = RUNTIME / package
        target_dir.mkdir(exist_ok=True)
        for source, name in files:
            destination = target_dir / name
            if not destination.exists() or destination.read_bytes() != source.read_bytes():
                shutil.copy2(source, destination)
        package_init = target_dir / "__init__.py"
        if not package_init.exists():
            package_init.write_text(f'"""Cloud runtime package {package}."""\n')


def runtime_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(RUNTIME.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.name.startswith(".") or path.suffix in {".md", ".tmp"} or path == RUNTIME / "validate.py":
            continue
        relative = path.relative_to(RUNTIME).as_posix()
        digest.update(relative.encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_tasks() -> list[dict]:
    tasks = []
    seen = set()
    with (RUNTIME / "tasks.jsonl").open() as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_id, split = row.get("id"), row.get("split")
            if split not in {"train", "test"}:
                raise ValueError(f"tasks.jsonl line {number}: split must be train or test")
            if not isinstance(task_id, int) or (split, task_id) in seen:
                raise ValueError(f"tasks.jsonl line {number}: task (split, id) must be unique")
            seen.add((split, task_id))
            tasks.append(row)
    if not tasks or {item["split"] for item in tasks} != {"train", "test"}:
        raise ValueError("tasks.jsonl must contain both train and test tasks")
    expected = {"train": 12_000, "test": 300}
    for split, count in expected.items():
        ids = sorted(row["id"] for row in tasks if row["split"] == split)
        if ids != list(range(count)):
            raise ValueError(f"Expected consecutive {split} IDs 0..{count - 1}")
    from physics_v4.tasks import load_task
    for split in expected:
        for index in (0, expected[split] // 2, expected[split] - 1):
            if load_task(index, split) != next(row for row in tasks
                                                if row["split"] == split and row["id"] == index):
                raise ValueError(f"v4 random-access task index differs at {split}:{index}")
    return sorted(tasks, key=lambda item: (item["split"], item["id"]))


def task_spec(row: dict, *, with_runtime: bool = False) -> TaskSpec:
    values = dict(
        name=f"v4-shot-{row['split']}-{row['id']:06d}",
        split=row["split"],
        run_command=(f"python -u -m physics_v4.harness --task-id {row['id']} "
                     f"--split {row['split']}"),
        tags=["8-ball", "physics-v4", "continuous-action"],
    )
    if with_runtime:
        values["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**values)


def uploaded_spec(digest: str) -> str:
    bench_id = read_state().get("specs", {}).get(digest)
    if not bench_id:
        raise RuntimeError("Current v4 source is not uploaded. Run `upload` first.")
    return bench_id


def generation_options(args: argparse.Namespace, model: str, *, training: bool = False) -> dict:
    temperature = args.temperature
    if temperature is None:
        temperature = 1.0 if training else 0.0
    qwen = model in TRAINABLE_QWEN
    turn_cap = args.max_output_tokens_per_turn or (1024 if qwen else 4096)
    trajectory_cap = args.max_output_tokens_per_trajectory or (1280 if qwen else 6144)
    return {
        "reasoning_effort": args.reasoning_effort or ("off" if qwen else "minimal"),
        "temperature": temperature,
        "max_output_tokens_per_turn": turn_cap,
        "max_output_tokens_per_trajectory": trajectory_cap,
    }


def validate_generation(options: dict) -> None:
    if options["max_output_tokens_per_trajectory"] < options["max_output_tokens_per_turn"]:
        raise ValueError("Trajectory output cap must be at least the per-turn cap")


def select_checkpoint(client: Client, training_id: str, model: str | None = None):
    run = client.rl.runs.retrieve(training_id)
    if run.status != "succeeded":
        raise RuntimeError(f"Training {training_id} is {run.status}; wait for success before resuming")
    if model and run.base_model_slug != model:
        raise RuntimeError(f"Training {training_id} used {run.base_model_slug}, not {model}")
    checkpoints = list(client.rl.checkpoints.list(training_id))
    deployable = [item for item in checkpoints if item.is_deployable]
    if not deployable:
        raise RuntimeError(f"Training {training_id} has no deployable checkpoint")
    return max(deployable, key=lambda item: item.step_index), run


def resolve_checkpoint_id(client: Client, checkpoint_id: str, model: str,
                          source_run_id: str | None = None):
    """Verify a committed, deployable checkpoint before cross-spec training."""
    if source_run_id:
        run_ids = [source_run_id]
    else:
        run_ids = []
        for state_path in (STATE, ROOT / ".trajectory-physics-v3-state.json",
                           ROOT / ".trajectory-physics-v2-state.json"):
            if state_path.exists():
                state = json.loads(state_path.read_text())
                run_ids.extend(entry["run_id"] for entry in state.get("operations", {}).values()
                               if entry.get("request", {}).get("kind") == "train"
                               and entry.get("run_id"))
        run_ids = list(dict.fromkeys(run_ids))
    owner = project_id(client)
    for run_id in run_ids:
        run = client.rl.runs.retrieve(run_id)
        if run.base_model_slug != model:
            if source_run_id:
                raise ValueError(f"Checkpoint run {run_id} uses {run.base_model_slug}, not {model}")
            continue
        if run.agent_id != owner:
            if source_run_id:
                raise ValueError(f"Checkpoint run {run_id} belongs to another project")
            continue
        for checkpoint in client.rl.checkpoints.list(run_id):
            if checkpoint.checkpoint_id != checkpoint_id:
                continue
            if checkpoint.base_model_slug != model or not checkpoint.is_deployable:
                raise ValueError("Parent checkpoint is not deployable for the requested base model")
            return checkpoint, run
    raise ValueError("Unknown parent checkpoint ID; pass --checkpoint-run-id to verify "
                     "a checkpoint from a run outside the local v2/v3/v4 state files")


def start_eval(client: Client, links: PlatformLinks, *, bench_id: str, model: str,
               options: dict, split: str, checkpoint_id: str | None, replicate: str,
               display_name: str) -> str:
    validate_generation(options)
    request = {
        "kind": "eval", "bench_id": bench_id, "model": model,
        "options": options, "split": split, "checkpoint_id": checkpoint_id,
        "replicate": replicate,
    }
    key, existing = reserve(request)
    if existing.get("run_id"):
        print("Existing evaluation:", existing["run_id"], links.evaluation(existing["run_id"]))
        return existing["run_id"]
    kwargs = dict(
        bench_id=bench_id, base_model_slug=model, task_split=split,
        options=options, display_name=display_name,
        idempotency_key=existing["idempotency_key"],
    )
    if checkpoint_id:
        kwargs["parent_checkpoint_id"] = checkpoint_id
    receipt = client.evals.create(**kwargs)
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id, links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def require_baseline(client: Client, bench_id: str, model: str, args: argparse.Namespace) -> None:
    evaluation_options = generation_options(args, model)
    request = {"kind": "eval", "bench_id": bench_id, "model": model,
               "options": evaluation_options, "split": "test", "checkpoint_id": None,
               "replicate": "primary"}
    record = read_state().get("operations", {}).get(identity_key(request), {})
    run_id = record.get("run_id")
    if not run_id:
        raise RuntimeError("Run and finish `baseline --model ...` before training")
    run = client.evals.runs.retrieve(run_id)
    if run.status != "completed":
        raise RuntimeError(f"Baseline {run_id} is {run.status}; wait for it to complete")
    progress = client.evals.runs.progress(run_id)
    if progress.live and progress.live.failed_rollouts:
        raise RuntimeError(f"Baseline {run_id} has {progress.live.failed_rollouts} failed rollouts")


def do_upload(client: Client, links: PlatformLinks, args: argparse.Namespace) -> None:
    stage_runtime()
    tasks = load_tasks()
    digest = runtime_digest()
    project = project_id(client)
    request = {"kind": "upload", "digest": digest, "project": project, "spec": SPEC_NAME}
    key, existing = reserve(request)
    bench_id = existing.get("bench_id")
    if bench_id:
        data = read_state()
        data.setdefault("specs", {})[digest] = bench_id
        write_state(data)
        print("Existing spec:", bench_id, links.spec(project, bench_id))
        return
    manifest = BenchmarkSpec(
        name=SPEC_NAME,
        description=(f"Full-control 8-ball shot training: {sum(t['split']=='train' for t in tasks)} "
                     f"train and {sum(t['split']=='test' for t in tasks)} held-out states; "
                     "Pooltool physics and validated continuous shot action."),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task_spec(row) for row in tasks],
    )
    if existing.get("operation_id"):
        operation = get_operation(client, existing["operation_id"])
    else:
        operation = start_push(
            client, manifest, agent_id=project, root=RUNTIME,
            build_images=True, idempotency_key=existing["idempotency_key"],
        )
        update(key, operation_id=operation.id)
        print("Upload operation:", operation.id, flush=True)
    result = operation.result(timeout=45 * 60)
    bench_id = result.status.bench_id
    if not bench_id:
        raise RuntimeError(f"Upload ended without a spec ID: {result.status}")
    update(key, bench_id=bench_id)
    state = read_state()
    state.setdefault("specs", {})[digest] = bench_id
    write_state(state)
    print("Spec:", bench_id, links.spec(project, bench_id), flush=True)
    readiness = client.specs.retrieve_readiness(bench_id)
    if not readiness.ready:
        raise RuntimeError(f"Uploaded spec is not ready: {readiness}")


def do_diagnose(client: Client, args: argparse.Namespace) -> None:
    stage_runtime()
    tasks = load_tasks()
    row = next((item for item in tasks if item["id"] == args.task_id
                and item["split"] == args.split), None)
    if row is None:
        raise RuntimeError(f"Task ({args.split}, {args.task_id}) not present in tasks.jsonl")
    digest = runtime_digest()
    model = model_slug(args.model)
    options = generation_options(args, model)
    validate_generation(options)
    request = {"kind": "diagnose", "digest": digest, "model": model,
               "split": args.split, "task_id": args.task_id, "options": options}
    key, existing = reserve(request)
    if existing.get("diagnostic_id"):
        print("Existing diagnostic:", existing["diagnostic_id"])
        return
    receipt = start_task_diagnostic(
        client, task_spec(row, with_runtime=True), agent_id=project_id(client),
        root=RUNTIME, base_model_slug=model, options=options,
    )
    update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
    print("Diagnostic submitted:", receipt.benchmark_diagnostic_id, flush=True)


def do_train(client: Client, links: PlatformLinks, args: argparse.Namespace,
             bench_id: str) -> None:
    model = model_slug(args.model)
    if model not in TRAINABLE_QWEN:
        raise ValueError("RL training requires Qwen 4b, 35b, or 27b")
    if args.steps is None or args.steps < 1:
        raise ValueError("Specify a positive --steps for training")
    if args.group_size < 2 or args.batch_size < 1:
        raise ValueError("GSPO training needs group-size >= 2 and batch-size >= 1")
    require_baseline(client, bench_id, model, args)
    if args.resume_from and args.parent_checkpoint_id:
        raise ValueError("Choose either --resume-from or --parent-checkpoint-id")
    if args.checkpoint_run_id and not args.parent_checkpoint_id:
        raise ValueError("--checkpoint-run-id requires --parent-checkpoint-id")
    parent_checkpoint_id = args.parent_checkpoint_id
    parent_run_id = None
    parent_step = None
    if parent_checkpoint_id and not args.weights_only:
        raise ValueError("--parent-checkpoint-id requires --weights-only for a fresh v4 dataset position")
    if parent_checkpoint_id:
        checkpoint, parent_run = resolve_checkpoint_id(
            client, parent_checkpoint_id, model, args.checkpoint_run_id)
        parent_run_id, parent_step = parent_run.training_run_id, checkpoint.step_index
    if args.resume_from:
        checkpoint, parent_run = select_checkpoint(client, args.resume_from, model)
        if parent_run.bench_id != bench_id and not args.weights_only:
            raise ValueError("Continuation across spec versions requires --weights-only "
                             "so the new training dataset starts at its first state")
        parent_checkpoint_id = checkpoint.checkpoint_id
        parent_run_id, parent_step = parent_run.training_run_id, checkpoint.step_index
    concurrent = args.max_concurrent or max(args.batch_size * args.group_size + 1,
                                            args.batch_size * args.group_size * 3 // 2)
    options = {
        **generation_options(args, model, training=True),
        "algorithm": args.algorithm,
        "num_steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_concurrent_trajectories": concurrent,
        "val_interval_steps": args.val_interval,
        "val_num_tasks": args.val_tasks,
        "val_temperature": 0.0,
        "val_max_output_tokens_per_turn": generation_options(args, model)["max_output_tokens_per_turn"],
        "val_max_output_tokens_per_trajectory": generation_options(args, model)["max_output_tokens_per_trajectory"],
    }
    if args.weights_only:
        if not parent_checkpoint_id:
            raise ValueError("--weights-only requires --resume-from or --parent-checkpoint-id")
        options["load_weights_only"] = True
    validate_generation(options)
    request = {
        "kind": "train", "bench_id": bench_id, "model": model,
        "options": options, "parent_checkpoint_id": parent_checkpoint_id,
        "parent_run_id": parent_run_id, "parent_step": parent_step,
        "resume_from": args.resume_from, "replicate": args.replicate,
    }
    key, existing = reserve(request)
    if existing.get("run_id"):
        print("Existing training:", existing["run_id"], links.training(existing["run_id"]))
        return
    kwargs = dict(
        bench_id=bench_id, base_model_slug=model, options=options,
        display_name=f"8-ball v4 {model.split('/')[-1]} stage ({args.steps} steps)",
        idempotency_key=existing["idempotency_key"],
    )
    if parent_checkpoint_id:
        kwargs["parent_checkpoint_id"] = parent_checkpoint_id
    receipt = client.rl.train(**kwargs)
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id, links.training(receipt.training_run_id), flush=True)


def do_checkpoint_eval(client: Client, links: PlatformLinks,
                       args: argparse.Namespace, bench_id: str) -> None:
    if args.checkpoint_id and args.training_id:
        raise ValueError("Choose either --checkpoint-id or --training-id")
    if args.checkpoint_id:
        model = model_slug(args.model)
        start_eval(
            client, links, bench_id=bench_id, model=model,
            options=generation_options(args, model), split="test",
            checkpoint_id=args.checkpoint_id, replicate=args.replicate,
            display_name=f"8-ball v4 {model.split('/')[-1]} checkpoint full held-out eval",
        )
        return
    training_id = args.training_id
    if not training_id:
        candidates = [entry for entry in read_state().get("operations", {}).values()
                      if entry["request"]["kind"] == "train"
                      and entry["request"]["bench_id"] == bench_id
                      and entry["request"]["model"] == model_slug(args.model)
                      and entry.get("run_id")]
        if not candidates:
            raise RuntimeError("No v4 training found; pass --training-id")
        training_id = candidates[-1]["run_id"]
    checkpoint, run = select_checkpoint(client, training_id)
    if run.base_model_slug != model_slug(args.model):
        raise RuntimeError(f"Pass --model for the checkpoint model {run.base_model_slug}")
    options = generation_options(args, run.base_model_slug)
    start_eval(
        client, links, bench_id=bench_id, model=run.base_model_slug,
        options=options, split="test", checkpoint_id=checkpoint.checkpoint_id,
        replicate=args.replicate,
        display_name=f"8-ball v4 checkpoint step {checkpoint.step_index} full held-out eval",
    )


def do_status(client: Client, links: PlatformLinks) -> None:
    data = read_state()
    if not data.get("operations"):
        print("No v4 Trajectory operations recorded yet.")
        return
    project = project_id(client)
    for digest, bench_id in data.get("specs", {}).items():
        print("Spec", digest[:12], bench_id, links.spec(project, bench_id))
    for entry in data["operations"].values():
        request = entry["request"]
        kind = request["kind"]
        if kind == "upload" and not entry.get("bench_id"):
            print("Upload", entry.get("operation_id", "pending"), request["digest"][:12])
        elif kind == "diagnose" and entry.get("diagnostic_id"):
            diagnostic_id = entry["diagnostic_id"]
            result = client.diagnostics.get_status(diagnostic_id)
            print("Diagnostic", diagnostic_id, request["model"], result.status)
            if result.status in {"completed", "failed", "cancelled"}:
                report = client.diagnostics.get_diagnostics(diagnostic_id)
                print("  results", [(x.status, x.termination_reason, x.reward)
                                    for x in report.tasks])
                if report.eval_run_id:
                    print("  eval", links.evaluation(report.eval_run_id))
        elif kind == "eval" and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            print("Evaluation", run_id, request["model"], run.status,
                  "mean", run.reward_mean,
                  "scored", progress.live.scored_rollouts if progress.live else None,
                  "failed", progress.live.failed_rollouts if progress.live else None,
                  "remaining", progress.remaining_rollouts,
                  links.evaluation(run_id))
        elif kind == "train" and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, request["model"], run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), "failure", run.failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["models", "diagnose", "upload", "baseline",
                                            "eval", "train", "checkpoint-eval", "status", "costs"])
    parser.add_argument("--model", default="35b", help="4b, 35b, 27b, claude, gpt, or a Trajectory slug")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--checkpoint-id", help="For `eval` or `checkpoint-eval`: use this checkpoint")
    parser.add_argument("--training-id", help="For `checkpoint-eval`: training run to inspect")
    parser.add_argument("--steps", type=int, help="Required for `train`; optimizer steps in this stage")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--val-interval", type=int, default=50)
    parser.add_argument("--val-tasks", type=int, default=32)
    parser.add_argument("--algorithm", choices=["gspo", "grpo", "importance_sampling", "score_centering"],
                        default="gspo")
    parser.add_argument("--resume-from", help="Completed training run whose final checkpoint starts this stage")
    parser.add_argument("--parent-checkpoint-id", help="Specific checkpoint, including from a still-running pilot; use with --weights-only")
    parser.add_argument("--checkpoint-run-id", help="Source run for --parent-checkpoint-id if it is not in the local state files")
    parser.add_argument("--weights-only", action="store_true", help="Restart optimizer from resumed weights")
    parser.add_argument("--reasoning-effort", help="Defaults to off for Qwen, minimal for Claude/GPT")
    parser.add_argument("--temperature", type=float,
                        help="Defaults to 0 for eval/diagnostic, 1 for training")
    parser.add_argument("--max-output-tokens-per-turn", type=int,
                        help="Defaults to 1024 for Qwen, 4096 for Claude/GPT")
    parser.add_argument("--max-output-tokens-per-trajectory", type=int,
                        help="Defaults to 1280 for Qwen, 6144 for Claude/GPT")
    parser.add_argument("--replicate", default="primary",
                        help="Change only to request an intentional independent run")
    args = parser.parse_args()
    client = checked_client()
    links = PlatformLinks.from_client(client)

    if args.command == "models":
        for model in client.rl.list_models().items:
            if model.base_model_slug in TRAINABLE_QWEN:
                print(model.base_model_slug, model.model_name,
                      "$/M prefill", model.pricing.input,
                      "$/M output", model.pricing.output)
        return
    if args.command == "costs":
        first_page = client.billing.list_run_costs(limit=50)
        cents = sum(item.cents for item in first_page.items)
        for offset in range(50, first_page.total, 50):
            cents += sum(item.cents for item in
                         client.billing.list_run_costs(offset=offset, limit=50).items)
        print("Billed runs (last 30 days):", first_page.total,
              "USD", round(cents / 100, 2))
        print("Billing can lag; the SDK does not expose remaining credits.")
        return
    if args.command == "status":
        do_status(client, links)
        return
    if args.command == "diagnose":
        do_diagnose(client, args)
        return
    if args.command == "upload":
        do_upload(client, links, args)
        return

    # Evaluations and training must use the uploaded, staged runtime. Source files
    # may evolve independently after upload; only `upload` refreshes this snapshot.
    digest = runtime_digest()
    bench_id = uploaded_spec(digest)
    model = model_slug(args.model)
    if args.command in {"baseline", "eval"}:
        split = "test" if args.command == "baseline" else args.split
        checkpoint_id = None if args.command == "baseline" else args.checkpoint_id
        start_eval(
            client, links, bench_id=bench_id, model=model,
            options=generation_options(args, model), split=split,
            checkpoint_id=checkpoint_id, replicate=args.replicate,
            display_name=f"8-ball v4 {model.split('/')[-1]} full {split} evaluation",
        )
    elif args.command == "train":
        do_train(client, links, args, bench_id)
    elif args.command == "checkpoint-eval":
        do_checkpoint_eval(client, links, args, bench_id)


if __name__ == "__main__":
    main()
