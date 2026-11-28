"""Stage and manage the *later* Trajectory full-game league curriculum.

This module has no side effects on import. ``plan`` is entirely offline. The
other commands require the sf-hackathon account and only create cloud resources
when explicitly invoked. A training stage must start from a committed,
deployable shot-trained checkpoint and pass a complete league baseline first.
An explicit ``--source-checkpoint-id`` may select one from a succeeded, running,
or cancelled source run. Omit it to use the latest deployable checkpoint from
a succeeded run.

Examples:
    .venv/bin/python league_v4_run.py plan --steps 10
    .venv/bin/python league_v4_run.py diagnose --episode-id 0 --model 27b
    .venv/bin/python league_v4_run.py diagnose --episode-id 1 --model 27b
    .venv/bin/python league_v4_run.py upload
    .venv/bin/python league_v4_run.py baseline --source-training-id trn_... --source-checkpoint-id ckpt_... --model 27b
    .venv/bin/python league_v4_run.py train --source-training-id trn_... --source-checkpoint-id ckpt_... --model 27b --steps 10
    .venv/bin/python league_v4_run.py checkpoint-eval --training-id trn_... --model 27b

Use ``--opponent frozen --deployment-id dpy_...`` consistently for all stages
when training against a deployed fixed policy. The spec references an existing
organization secret; the launcher never creates or prints its value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from league_v4.packaging import stage_runtime
from league_v4.spec import build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-league-v4-state.json"
ORG_KEY = "sf-hackathon"
PROJECT_NAME = "eight-ball-shot-selection"
MODEL_ALIASES = {
    "4b": "Qwen/Qwen3.5-4B",
    "35b": "Qwen/Qwen3.6-35B-A3B",
    "27b": "Qwen/Qwen3.8-27B",
    "claude": "anthropic/claude-sonnet-5.5",
    "gpt": "openai/gpt-6.1-sol",
}
TRAINABLE = {MODEL_ALIASES[name] for name in ("4b", "35b", "27b")}
# Indicative catalog rates observed on 2026-11-25; live prices can change.
CATALOG_USD_PER_MILLION = {
    MODEL_ALIASES["35b"]: (0.432, 1.2864),
    MODEL_ALIASES["27b"]: (0.672, 5.376),
}
MAX_SHOTS = 80
TURN_TOKEN_CAP = 1024
TRAJECTORY_TOKEN_CAP = MAX_SHOTS * TURN_TOKEN_CAP


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(value: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def request_key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    data = read_state()
    key = request_key(request)
    if key not in data.setdefault("operations", {}):
        data["operations"][key] = {
            "request": request,
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-league-v4:" + key)),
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
        raise RuntimeError(f"Expected one project named {PROJECT_NAME}; found {len(matches)}")
    return matches[0].agent_id


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def spec_request(args: argparse.Namespace, digest: str) -> dict:
    # The manifest settings matter even if the Docker context is byte-identical.
    build_spec(train_games=args.train_games, test_games=args.test_games,
               opponent=args.opponent, deployment_id=args.deployment_id,
               search_simulations=args.search_simulations)
    return {
        "runtime_digest": digest,
        "train_games": args.train_games,
        "test_games": args.test_games,
        "opponent": args.opponent,
        "deployment_id": args.deployment_id if args.opponent == "frozen" else None,
        "search_simulations": args.search_simulations if args.opponent == "physics" else None,
    }


def current_spec_key(args: argparse.Namespace) -> str:
    with tempfile.TemporaryDirectory(prefix="pool-league-v4-") as temporary:
        root = stage_runtime(temporary)
        return request_key(spec_request(args, runtime_digest(root)))


def uploaded_spec(args: argparse.Namespace) -> str:
    key = current_spec_key(args)
    bench_id = read_state().get("specs", {}).get(key)
    if not bench_id:
        raise RuntimeError("This exact league runtime and task configuration is not uploaded. Run upload first.")
    return bench_id


def generation_options(args: argparse.Namespace, model: str, *, training: bool = False) -> dict:
    qwen = model in TRAINABLE
    turn_cap = args.max_output_tokens_per_turn or (TURN_TOKEN_CAP if qwen else 1024)
    trajectory_cap = args.max_output_tokens_per_trajectory or (MAX_SHOTS * turn_cap)
    if turn_cap < 1 or trajectory_cap < MAX_SHOTS * turn_cap:
        raise ValueError("The output budget must cover 80 possible actor turns")
    if args.max_turns < MAX_SHOTS * 2:
        raise ValueError("At least 160 trajectory turns are needed for an 80-shot game")
    if args.trajectory_timeout < 1:
        raise ValueError("Trajectory timeout must be positive")
    return {
        "reasoning_effort": args.reasoning_effort or ("off" if qwen else "minimal"),
        "temperature": args.temperature if args.temperature is not None else (1.0 if training else 0.0),
        "max_output_tokens_per_turn": turn_cap,
        "max_output_tokens_per_trajectory": trajectory_cap,
        "max_turns_per_trajectory": args.max_turns,
        "trajectory_timeout_seconds": args.trajectory_timeout,
    }


def latest_checkpoint(client: Client, training_id: str, model: str,
                      checkpoint_id: str | None = None):
    run = client.rl.runs.retrieve(training_id)
    if checkpoint_id is None and run.status != "succeeded":
        raise RuntimeError(
            f"Training {training_id} is {run.status}; wait for success or select an explicit checkpoint"
        )
    if checkpoint_id is not None and run.status not in {"succeeded", "running", "cancelled"}:
        raise RuntimeError(
            f"Training {training_id} is {run.status}; only succeeded, running, or cancelled sources are allowed"
        )
    if run.base_model_slug != model:
        raise RuntimeError(f"Training {training_id} used {run.base_model_slug}, not {model}")

    def verified(item):
        if item.training_run_id != training_id:
            raise RuntimeError(
                f"Checkpoint {item.checkpoint_id} belongs to {item.training_run_id}, not {training_id}"
            )
        if item.base_model_slug != model:
            raise RuntimeError(
                f"Checkpoint {item.checkpoint_id} uses {item.base_model_slug}, not {model}"
            )
        if not item.is_deployable:
            raise RuntimeError(f"Checkpoint {item.checkpoint_id} is not deployable")
        return item

    checkpoints = list(client.rl.checkpoints.list(training_id))
    if checkpoint_id is not None:
        selected = next((item for item in checkpoints
                         if item.checkpoint_id == checkpoint_id), None)
        if selected is None:
            raise ValueError(f"Checkpoint {checkpoint_id} does not belong to training {training_id}")
        return verified(selected)
    checkpoints = [item for item in checkpoints if item.is_deployable]
    if not checkpoints:
        raise RuntimeError(f"Training {training_id} has no deployable checkpoint")
    return verified(max(checkpoints, key=lambda item: item.step_index))


def do_upload(client: Client, links: PlatformLinks, args: argparse.Namespace) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-league-v4-") as temporary:
        root = stage_runtime(temporary)
        configuration = spec_request(args, runtime_digest(root))
        spec_key = request_key(configuration)
        request = {"kind": "upload", "project": project, "spec": configuration}
        key, record = reserve(request)
        if record.get("bench_id"):
            data = read_state()
            data.setdefault("specs", {})[spec_key] = record["bench_id"]
            write_state(data)
            print("Existing spec:", record["bench_id"], links.spec(project, record["bench_id"]))
            readiness = client.specs.retrieve_readiness(record["bench_id"])
            if not readiness.ready:
                raise RuntimeError(f"Spec is not ready: {readiness}")
            return
        manifest = build_spec(
            train_games=args.train_games, test_games=args.test_games,
            opponent=args.opponent, deployment_id=args.deployment_id,
            search_simulations=args.search_simulations,
        )
        if record.get("operation_id"):
            operation = get_operation(client, record["operation_id"])
        else:
            operation = start_push(
                client, manifest, agent_id=project, root=root, build_images=True,
                idempotency_key=record["idempotency_key"],
            )
            update(key, operation_id=operation.id)
            print("Upload operation:", operation.id, flush=True)
        result = operation.result(timeout=45 * 60)
        bench_id = result.status.bench_id
        if not bench_id:
            raise RuntimeError(f"Upload ended without a spec ID: {result.status}")
        update(key, bench_id=bench_id)
        data = read_state()
        data.setdefault("specs", {})[spec_key] = bench_id
        write_state(data)
        print("Spec:", bench_id, links.spec(project, bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Spec is not ready: {readiness}")


def do_diagnose(client: Client, args: argparse.Namespace) -> None:
    if args.episode_id not in (0, 1):
        raise ValueError("Diagnose paired opening seats with --episode-id 0 and 1")
    project = project_id(client)
    model = model_slug(args.model)
    options = generation_options(args, model)
    with tempfile.TemporaryDirectory(prefix="pool-league-v4-") as temporary:
        root = stage_runtime(temporary)
        configuration = spec_request(args, runtime_digest(root))
        request = {"kind": "diagnose", "spec": configuration, "model": model,
                   "episode_id": args.episode_id, "options": options,
                   "replicate": args.replicate}
        key, record = reserve(request)
        if record.get("diagnostic_id"):
            print("Existing diagnostic:", record["diagnostic_id"])
            return
        if record.get("submitted"):
            raise RuntimeError("Diagnostic receipt was lost; inspect the Trajectory dashboard before retrying")
        # The SDK's diagnostic helper has no idempotency key. Never silently
        # relaunch when its receipt may have been lost after submission.
        update(key, submitted=True)
        task = task_spec(args.episode_id, "test", opponent=args.opponent,
                         deployment_id=args.deployment_id,
                         search_simulations=args.search_simulations)
        task.runtime = DockerfileBuild("Dockerfile")
        receipt = start_task_diagnostic(
            client, task, agent_id=project, root=root,
            base_model_slug=model, options=options,
        )
        update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
        print("Diagnostic submitted:", receipt.benchmark_diagnostic_id, flush=True)


def start_eval(client: Client, links: PlatformLinks, *, bench_id: str, model: str,
               options: dict, checkpoint_id: str | None, replicate: str,
               display_name: str) -> str:
    request = {"kind": "eval", "bench_id": bench_id, "model": model,
               "options": options, "checkpoint_id": checkpoint_id,
               "replicate": replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing evaluation:", record["run_id"], links.evaluation(record["run_id"]))
        return record["run_id"]
    kwargs = dict(
        bench_id=bench_id, base_model_slug=model, task_split="test",
        options=options, display_name=display_name,
        idempotency_key=record["idempotency_key"],
    )
    if checkpoint_id:
        kwargs["parent_checkpoint_id"] = checkpoint_id
    receipt = client.evals.create(**kwargs)
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id, links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def require_diagnostics(client: Client, args: argparse.Namespace, model: str) -> None:
    options = generation_options(args, model)
    configuration_key = current_spec_key(args)
    records = read_state().get("operations", {}).values()
    for episode_id in (0, 1):
        matching = [item for item in records if item["request"]["kind"] == "diagnose"
                    and request_key(item["request"]["spec"]) == configuration_key
                    and item["request"]["model"] == model
                    and item["request"]["episode_id"] == episode_id
                    and item["request"]["options"] == options
                    and item.get("diagnostic_id")]
        if not matching:
            raise RuntimeError(f"Run diagnose --episode-id {episode_id} with these settings first")
        diagnostic_id = matching[-1]["diagnostic_id"]
        status = client.diagnostics.get_status(diagnostic_id)
        if status.status != "completed":
            raise RuntimeError(f"Diagnostic {diagnostic_id} is {status.status}")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if report.failure or not report.tasks or any(task.status != "completed" or
                                   task.termination_reason != "ENV_DONE" or
                                   task.reward is None for task in report.tasks):
            raise RuntimeError(f"Diagnostic {diagnostic_id} has missing or failed native grades")


def require_baseline(client: Client, bench_id: str, model: str,
                     checkpoint_id: str, options: dict, expected_games: int,
                     replicate: str = "primary") -> str:
    request = {"kind": "eval", "bench_id": bench_id, "model": model,
               "options": options, "checkpoint_id": checkpoint_id,
               "replicate": replicate}
    record = read_state().get("operations", {}).get(request_key(request), {})
    run_id = record.get("run_id")
    if not run_id:
        raise RuntimeError("Run baseline on this shot-trained checkpoint and exact league spec first")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if run.status != "completed" or not live or live.failed_rollouts or \
            live.scored_rollouts != expected_games or progress.remaining_rollouts:
        raise RuntimeError(f"Baseline {run_id} did not cleanly score all {expected_games} games")
    return run_id


def do_train(client: Client, links: PlatformLinks, args: argparse.Namespace,
             bench_id: str) -> None:
    model = model_slug(args.model)
    if model not in TRAINABLE:
        raise ValueError("League RL requires a trainable Qwen model")
    if not args.source_training_id:
        raise ValueError("League RL requires --source-training-id from the shot curriculum")
    if not args.steps or args.steps < 1:
        raise ValueError("Specify positive --steps")
    if args.group_size < 2 or args.batch_size < 1:
        raise ValueError("GSPO/GRPO needs group-size >= 2 and batch-size >= 1")
    if args.val_interval < 0 or args.val_tasks < 1:
        raise ValueError("Validation interval and task count must be nonnegative/positive")
    checkpoint = latest_checkpoint(client, args.source_training_id, model,
                                   args.source_checkpoint_id)
    if args.resume_training_state:
        source_run = client.rl.runs.retrieve(args.source_training_id)
        if source_run.status != "succeeded" or source_run.bench_id != bench_id:
            raise RuntimeError(
                "Full optimizer resume requires a succeeded run on this exact league spec"
            )
        for field, requested in (("algorithm", args.algorithm),
                                 ("batch_size", args.batch_size),
                                 ("group_size", args.group_size)):
            if getattr(source_run.options, field) != requested:
                raise RuntimeError(f"Full optimizer resume requires the source {field} setting")
    eval_options = generation_options(args, model)
    require_diagnostics(client, args, model)
    require_baseline(client, bench_id, model, checkpoint.checkpoint_id,
                     eval_options, args.test_games, args.replicate)
    concurrency = args.max_concurrent or max(args.batch_size * args.group_size + 1,
                                              args.batch_size * args.group_size * 5 // 4)
    if concurrency <= args.batch_size * args.group_size:
        raise ValueError("Concurrency must exceed batch-size × group-size")
    options = {
        **generation_options(args, model, training=True),
        "algorithm": args.algorithm,
        "num_steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_concurrent_trajectories": concurrency,
        "val_interval_steps": args.val_interval,
        "val_num_tasks": args.val_tasks,
        "val_temperature": 0.0,
        "val_max_output_tokens_per_turn": eval_options["max_output_tokens_per_turn"],
        "val_max_output_tokens_per_trajectory": eval_options["max_output_tokens_per_trajectory"],
        "val_max_turns_per_trajectory": eval_options["max_turns_per_trajectory"],
        "val_trajectory_timeout_seconds": eval_options["trajectory_timeout_seconds"],
        # The documented explicit-state fork is used for continuation. A
        # prior run with load_weights_only=False was marked succeeded by the
        # service after zero optimizer steps; these flags make each state
        # component and the intended new-step count explicit.
        "load_weights_only": True,
    }
    if args.resume_training_state:
        options.update(load_optimizer=True, load_scheduler=True,
                       load_dataset=True)
    request = {"kind": "train", "bench_id": bench_id, "model": model,
               "source_training_id": args.source_training_id,
               "parent_checkpoint_id": checkpoint.checkpoint_id,
               "options": options, "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing training:", record["run_id"], links.training(record["run_id"]))
        return
    receipt = client.rl.train(
        bench_id=bench_id, base_model_slug=model,
        parent_checkpoint_id=checkpoint.checkpoint_id,
        options=options,
        display_name=f"8-ball post-break league v4 {model.split('/')[-1]} ({args.steps} steps)",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)


def do_checkpoint_eval(client: Client, links: PlatformLinks,
                       args: argparse.Namespace, bench_id: str) -> None:
    if not args.training_id:
        raise ValueError("Pass --training-id for the completed league run")
    model = model_slug(args.model)
    checkpoint = latest_checkpoint(client, args.training_id, model)
    start_eval(
        client, links, bench_id=bench_id, model=model,
        options=generation_options(args, model),
        checkpoint_id=checkpoint.checkpoint_id, replicate=args.replicate,
        display_name=f"8-ball post-break league v4 checkpoint step {checkpoint.step_index} held-out matches",
    )


def do_status(client: Client, links: PlatformLinks) -> None:
    state = read_state()
    if not state.get("operations"):
        print("No league operations recorded.")
        return
    project = project_id(client)
    for key, bench_id in state.get("specs", {}).items():
        readiness = client.specs.retrieve_readiness(bench_id)
        print("Spec", key[:12], bench_id, "ready", readiness.ready,
              links.spec(project, bench_id))
    for record in state["operations"].values():
        request = record["request"]
        kind = request["kind"]
        if kind == "upload" and not record.get("bench_id"):
            print("Upload", record.get("operation_id", "pending"))
        elif kind == "diagnose":
            diagnostic_id = record.get("diagnostic_id")
            if not diagnostic_id:
                print("Diagnostic receipt missing", request["episode_id"])
                continue
            status = client.diagnostics.get_status(diagnostic_id)
            print("Diagnostic", diagnostic_id, request["episode_id"], status.status)
            if status.status in {"completed", "failed", "cancelled"}:
                report = client.diagnostics.get_diagnostics(diagnostic_id)
                print("  grades", [(item.status, item.termination_reason, item.reward)
                                   for item in report.tasks])
        elif kind == "eval" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            print("Evaluation", run_id, request["model"], run.status,
                  "mean", run.reward_mean,
                  "scored", progress.live.scored_rollouts if progress.live else None,
                  "failed", progress.live.failed_rollouts if progress.live else None,
                  links.evaluation(run_id))
        elif kind == "train" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, request["model"], run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), "failure", run.failure)


def estimate_cost(*, model: str, steps: int, batch_size: int, group_size: int,
                  val_interval: int, val_tasks: int, test_games: int,
                  actor_shots: int, input_tokens: int, output_tokens: int,
                  oversampling: float) -> dict:
    if model not in CATALOG_USD_PER_MILLION:
        raise ValueError("Offline catalog estimate is available for 27b and 35b only")
    if min(steps, batch_size, group_size, val_tasks, test_games,
           actor_shots, input_tokens, output_tokens) < 1 or val_interval < 0:
        raise ValueError("Cost inputs must be positive, except val_interval may be zero")
    if actor_shots > MAX_SHOTS or oversampling < 1:
        raise ValueError("Actor shots must be <=80 and oversampling >=1")
    rate_in, rate_out = CATALOG_USD_PER_MILLION[model]
    per_game = actor_shots * (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000
    train_games = steps * batch_size * group_size * oversampling
    validation_games = 0 if val_interval == 0 else (1 + math.ceil(steps / val_interval)) * val_tasks
    return {
        "assumed_actor_shots_per_game": actor_shots,
        "estimated_usd_per_game": round(per_game, 4),
        "estimated_training_games": round(train_games),
        "estimated_validation_games": validation_games,
        "estimated_test_baseline_games": test_games,
        "estimated_total_usd": round(per_game * (train_games + validation_games + test_games), 2),
    }


def do_plan(args: argparse.Namespace) -> None:
    model = model_slug(args.model)
    # Validate the manifest and token settings before printing an attractive estimate.
    spec_request(args, "offline")
    generation_options(args, model, training=True)
    steps = args.steps or 10
    estimate = estimate_cost(
        model=model, steps=steps, batch_size=args.batch_size,
        group_size=args.group_size, val_interval=args.val_interval,
        val_tasks=args.val_tasks, test_games=args.test_games,
        actor_shots=args.actor_shots, input_tokens=args.input_tokens,
        output_tokens=args.output_tokens, oversampling=args.oversampling,
    )
    stress = estimate_cost(
        model=model, steps=steps, batch_size=args.batch_size,
        group_size=args.group_size, val_interval=args.val_interval,
        val_tasks=args.val_tasks, test_games=args.test_games,
        actor_shots=MAX_SHOTS, input_tokens=max(args.input_tokens, 3000),
        output_tokens=generation_options(args, model)["max_output_tokens_per_turn"],
        oversampling=max(args.oversampling, 2.0),
    )
    print(json.dumps({
        "model": model, "steps": steps, "catalog_date": "2026-11-25",
        "nominal": estimate, "stress_case": stress,
        "notes": [
            "Indicative token charges only; Trajectory billing and catalog prices can differ.",
            "A complete game may use up to 80 learner calls; long games multiply spend.",
            "Frozen deployment tokens and sandbox/compute charges are excluded.",
            "No hard dollar cap is enforced; inspect a short pilot before scaling.",
        ],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "models", "upload", "diagnose",
                                            "baseline", "eval", "train",
                                            "checkpoint-eval", "status", "costs"))
    parser.add_argument("--model", default="35b")
    parser.add_argument("--train-games", type=int, default=1000)
    parser.add_argument("--test-games", type=int, default=80)
    parser.add_argument("--opponent", choices=("physics", "frozen"), default="physics")
    parser.add_argument("--deployment-id")
    parser.add_argument("--search-simulations", type=int, default=24)
    parser.add_argument("--episode-id", type=int, default=0)
    parser.add_argument("--source-training-id", help="Shot-training source run for baseline/train")
    parser.add_argument("--source-checkpoint-id", help="Committed deployable checkpoint from that run; defaults to latest of a succeeded run")
    parser.add_argument("--resume-training-state", action="store_true",
                        help="Continue optimizer and LR schedule from a succeeded run on this exact league spec")
    parser.add_argument("--training-id", help="Completed league run for checkpoint-eval")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=4)
    parser.add_argument("--algorithm", choices=("gspo", "grpo"), default="gspo")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-output-tokens-per-turn", type=int)
    parser.add_argument("--max-output-tokens-per-trajectory", type=int)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--trajectory-timeout", type=int, default=7200)
    parser.add_argument("--replicate", default="primary")
    parser.add_argument("--actor-shots", type=int, default=20,
                        help="For plan: assumed learner calls per game")
    parser.add_argument("--input-tokens", type=int, default=2000,
                        help="For plan: assumed input tokens per learner call")
    parser.add_argument("--output-tokens", type=int, default=150,
                        help="For plan: assumed output tokens per learner call")
    parser.add_argument("--oversampling", type=float, default=1.5,
                        help="For plan: attempted training trajectories per minimum required")
    args = parser.parse_args()
    if args.command == "plan":
        do_plan(args)
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "models":
        for item in client.rl.list_models().items:
            if item.base_model_slug in TRAINABLE:
                print(item.base_model_slug, "USD/M input", item.pricing.input,
                      "USD/M output", item.pricing.output)
        return
    if args.command == "costs":
        first = client.billing.list_run_costs(limit=50)
        cents = sum(item.cents for item in first.items)
        for offset in range(50, first.total, 50):
            cents += sum(item.cents for item in
                         client.billing.list_run_costs(offset=offset, limit=50).items)
        print("Billed runs (last 30 days):", first.total, "USD", round(cents / 100, 2))
        print("Billing can lag; remaining credits are not exposed by the SDK.")
        return
    if args.command == "status":
        do_status(client, links)
        return
    if args.command == "upload":
        do_upload(client, links, args)
        return
    if args.command == "diagnose":
        do_diagnose(client, args)
        return
    bench_id = uploaded_spec(args)
    model = model_slug(args.model)
    if args.command == "eval":
        start_eval(client, links, bench_id=bench_id, model=model,
                   options=generation_options(args, model), checkpoint_id=None,
                   replicate=args.replicate,
                   display_name=f"8-ball post-break league v4 {model.split('/')[-1]} held-out matches")
    elif args.command == "baseline":
        if not args.source_training_id:
            raise ValueError("Baseline requires --source-training-id")
        checkpoint = latest_checkpoint(client, args.source_training_id, model,
                                       args.source_checkpoint_id)
        start_eval(client, links, bench_id=bench_id, model=model,
                   options=generation_options(args, model),
                   checkpoint_id=checkpoint.checkpoint_id,
                   replicate=args.replicate,
                   display_name="8-ball post-break league v4 incoming shot policy baseline")
    elif args.command == "train":
        do_train(client, links, args, bench_id)
    elif args.command == "checkpoint-eval":
        do_checkpoint_eval(client, links, args, bench_id)


if __name__ == "__main__":
    main()
