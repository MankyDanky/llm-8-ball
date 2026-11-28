"""Idempotent Trajectory launcher for the isolated v5 full-game prompt test.

The learner sees the v5 shot observation. The fixed frozen opponent still sees
the v4 observation (see ``league_v5.harness.play_episode``). The 80 test games,
openings, physics, action parser, and rewards match league_v4. This launcher
uses a separate state file and hashes the complete staged runtime, including
the current playable server, before selecting an uploaded spec.

Examples (use the same deployment ID for every command):
    uv run python league_v5_run.py plan --deployment-id dpy_...
    uv run python league_v5_run.py diagnose --deployment-id dpy_... --episode-id 0
    uv run python league_v5_run.py diagnose --deployment-id dpy_... --episode-id 1
    uv run python league_v5_run.py upload --deployment-id dpy_...
    uv run python league_v5_run.py baseline --deployment-id dpy_... \
        --source-training-id trn_... --checkpoint-id cpt_...
    uv run python league_v5_run.py train --deployment-id dpy_... \
        --source-training-id trn_... --checkpoint-id cpt_... --steps 5
    uv run python league_v5_run.py status

Only upload, diagnose, baseline, and train create cloud resources. The pilot
requires both test-seat diagnostics and a clean 80-game zero-temperature
baseline of its exact incoming checkpoint. It starts a fresh optimizer from
that checkpoint's weights.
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
from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from league_v5.packaging import stage_runtime
from league_v5.spec import SPEC_NAME, TEST_GAMES, TRAIN_GAMES, build_spec, task_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-league-v5-state.json"
ORG_KEY = "sf-hackathon"
PROJECT_NAME = "eight-ball-shot-selection"
MODELS = {
    "35b": "Qwen/Qwen3.6-35B-A3B",
    "27b": "Qwen/Qwen3.8-27B",
    "4b": "Qwen/Qwen3.5-4B",
}
MAX_SHOTS = 80
TURN_TOKEN_CAP = 1024
MAX_PILOT_STEPS = 25


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(value: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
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
            "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-league-v5:" + key)),
        }
        write_state(data)
    return key, operations[key]


def update(key: str, **fields: object) -> dict:
    data = read_state()
    record = data["operations"][key]
    record.update(fields)
    write_state(data)
    return record


def model_slug(value: str) -> str:
    model = MODELS.get(value, value)
    if model not in MODELS.values():
        raise ValueError("League v5 pilot supports the listed trainable Qwen models only")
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
    with tempfile.TemporaryDirectory(prefix="pool-league-v5-digest-") as temporary:
        return runtime_digest(stage_runtime(temporary))


def spec_request(args: argparse.Namespace, digest: str) -> dict:
    build_spec(opponent=args.opponent, deployment_id=args.deployment_id,
               search_simulations=args.search_simulations)
    return {
        "runtime_digest": digest,
        "spec_name": SPEC_NAME,
        "train_games": TRAIN_GAMES,
        "test_games": TEST_GAMES,
        "opponent": args.opponent,
        "deployment_id": args.deployment_id if args.opponent == "frozen" else None,
        "search_simulations": args.search_simulations if args.opponent == "physics" else None,
    }


def current_spec_key(args: argparse.Namespace, digest: str | None = None) -> str:
    return request_key(spec_request(args, digest or current_digest()))


def uploaded_spec(client: Client, args: argparse.Namespace, digest: str) -> str:
    spec_key = current_spec_key(args, digest)
    bench_id = read_state().get("specs", {}).get(spec_key)
    if not bench_id:
        raise RuntimeError("This exact league v5 runtime and opponent are not uploaded; run upload first")
    readiness = client.specs.retrieve_readiness(bench_id)
    if not readiness.ready:
        raise RuntimeError(f"Spec {bench_id} is not ready: {readiness}")
    return bench_id


def generation_options(*, training: bool = False) -> dict:
    return {
        "reasoning_effort": "off",
        "temperature": 1.0 if training else 0.0,
        "max_output_tokens_per_turn": TURN_TOKEN_CAP,
        "max_output_tokens_per_trajectory": MAX_SHOTS * TURN_TOKEN_CAP,
        "max_turns_per_trajectory": 200,
        "trajectory_timeout_seconds": 7200,
    }


def verify_checkpoint(client: Client, training_id: str | None,
                      checkpoint_id: str | None, model: str) -> object:
    if not training_id or not checkpoint_id:
        raise ValueError("Pass both --source-training-id and --checkpoint-id")
    run = client.rl.runs.retrieve(training_id)
    if run.base_model_slug != model or run.agent_id != project_id(client):
        raise ValueError("Source run model or project does not match the league v5 request")
    if run.status not in {"succeeded", "running", "cancelled"}:
        raise ValueError(f"Source run {training_id} has unsuitable status {run.status}")
    for checkpoint in client.rl.checkpoints.list(training_id):
        if checkpoint.checkpoint_id == checkpoint_id:
            if checkpoint.training_run_id != training_id:
                raise ValueError("Checkpoint belongs to a different training run")
            if checkpoint.base_model_slug != model or not checkpoint.is_deployable:
                raise ValueError("Source checkpoint is not deployable for this model")
            return checkpoint
    raise ValueError("Checkpoint is not owned by the specified source training run")


def upload(client: Client, links: PlatformLinks, args: argparse.Namespace) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-league-v5-upload-") as temporary:
        root = stage_runtime(temporary)
        digest = runtime_digest(root)
        configuration = spec_request(args, digest)
        spec_key = request_key(configuration)
        request = {"kind": "upload", "project_id": project, "spec": configuration}
        key, record = reserve(request)
        if record.get("bench_id"):
            data = read_state()
            data.setdefault("specs", {})[spec_key] = record["bench_id"]
            write_state(data)
            print("Existing league v5 spec:", record["bench_id"],
                  links.spec(project, record["bench_id"]))
            uploaded_spec(client, args, digest)
            return
        if record.get("operation_id"):
            operation = get_operation(client, record["operation_id"])
        else:
            operation = start_push(
                client, build_spec(opponent=args.opponent,
                                   deployment_id=args.deployment_id,
                                   search_simulations=args.search_simulations),
                agent_id=project, root=root, build_images=True,
                idempotency_key=record["idempotency_key"],
            )
            update(key, operation_id=operation.id)
            print("Upload operation:", operation.id, flush=True)
        try:
            result = operation.result(timeout=args.wait_seconds)
        except TimeoutError:
            print("Upload still running:", operation.id,
                  "(rerun upload to reconnect)", flush=True)
            return
        bench_id = result.status.bench_id
        if not bench_id:
            raise RuntimeError(f"Upload ended without a benchmark ID: {result.status}")
        update(key, bench_id=bench_id)
        data = read_state()
        data.setdefault("specs", {})[spec_key] = bench_id
        write_state(data)
        print("League v5 spec:", bench_id, links.spec(project, bench_id), flush=True)
        uploaded_spec(client, args, digest)


def diagnose(client: Client, args: argparse.Namespace, digest: str) -> str:
    if args.episode_id not in (0, 1):
        raise ValueError("Diagnose paired test-opening seats with --episode-id 0 and 1")
    model = model_slug(args.model)
    configuration = spec_request(args, digest)
    request = {"kind": "diagnose", "spec": configuration, "model": model,
               "episode_id": args.episode_id, "options": generation_options()}
    key, record = reserve(request)
    if record.get("diagnostic_id"):
        print("Existing diagnostic:", record["diagnostic_id"])
        return record["diagnostic_id"]
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt was lost; inspect Trajectory before retrying")
    with tempfile.TemporaryDirectory(prefix="pool-league-v5-diagnostic-") as temporary:
        root = stage_runtime(temporary)
        if runtime_digest(root) != digest:
            raise RuntimeError("Runtime changed while preparing diagnostic")
        task = task_spec(args.episode_id, "test", opponent=args.opponent,
                         deployment_id=args.deployment_id,
                         search_simulations=args.search_simulations)
        task.runtime = DockerfileBuild("Dockerfile")
        # The diagnostic helper has no idempotency key. A lost receipt must
        # not silently start another paid match.
        update(key, submitted=True)
        receipt = start_task_diagnostic(
            client, task, agent_id=project_id(client), root=root,
            base_model_slug=model, options=request["options"],
        )
    update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
    print("Diagnostic submitted:", receipt.benchmark_diagnostic_id, flush=True)
    return receipt.benchmark_diagnostic_id


def require_diagnostics(client: Client, args: argparse.Namespace,
                        digest: str, model: str) -> None:
    configuration = spec_request(args, digest)
    for episode_id in (0, 1):
        request = {"kind": "diagnose", "spec": configuration, "model": model,
                   "episode_id": episode_id, "options": generation_options()}
        record = read_state().get("operations", {}).get(request_key(request), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id:
            raise RuntimeError(f"Run diagnose --episode-id {episode_id} before league v5 training")
        status = client.diagnostics.get_status(diagnostic_id)
        if status.status != "completed":
            raise RuntimeError(f"Diagnostic {diagnostic_id} is {status.status}")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if (report.failure or not report.tasks or
                any(task.status != "completed" or task.termination_reason != "ENV_DONE" or
                    task.reward is None for task in report.tasks)):
            raise RuntimeError(f"Diagnostic {diagnostic_id} has no clean native grade")


def baseline(client: Client, links: PlatformLinks, args: argparse.Namespace,
             bench_id: str) -> str:
    model = model_slug(args.model)
    verify_checkpoint(client, args.source_training_id, args.checkpoint_id, model)
    request = {"kind": "baseline", "bench_id": bench_id, "model": model,
               "checkpoint_id": args.checkpoint_id, "task_split": "test",
               "task_count": TEST_GAMES, "options": generation_options(),
               "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing 80-game baseline:", record["run_id"],
              links.evaluation(record["run_id"]))
        return record["run_id"]
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=model, task_split="test",
        parent_checkpoint_id=args.checkpoint_id, options=request["options"],
        display_name=f"8-ball league v5 {model.split('/')[-1]} same-checkpoint 80-game baseline",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Baseline:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def require_baseline(client: Client, bench_id: str, model: str,
                     checkpoint_id: str, replicate: str) -> str:
    request = {"kind": "baseline", "bench_id": bench_id, "model": model,
               "checkpoint_id": checkpoint_id, "task_split": "test",
               "task_count": TEST_GAMES, "options": generation_options(),
               "replicate": replicate}
    record = read_state().get("operations", {}).get(request_key(request), {})
    run_id = record.get("run_id")
    if not run_id:
        raise RuntimeError("Run the exact incoming checkpoint on all 80 v5 test games first")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.status != "completed" or not live or live.failed_rollouts or
            live.scored_rollouts != TEST_GAMES or progress.remaining_rollouts):
        raise RuntimeError(f"Baseline {run_id} did not cleanly score all 80 games")
    return run_id


def train(client: Client, links: PlatformLinks, args: argparse.Namespace,
          bench_id: str, digest: str) -> str:
    model = model_slug(args.model)
    if not args.steps or not 1 <= args.steps <= MAX_PILOT_STEPS:
        raise ValueError(f"Pilot --steps must be 1..{MAX_PILOT_STEPS}")
    if args.batch_size < 1 or args.group_size < 2:
        raise ValueError("GSPO requires batch-size >=1 and group-size >=2")
    if args.val_interval < 0 or args.val_tasks < 1:
        raise ValueError("Validation interval/count must be nonnegative/positive")
    checkpoint = verify_checkpoint(client, args.source_training_id,
                                   args.checkpoint_id, model)
    require_diagnostics(client, args, digest, model)
    require_baseline(client, bench_id, model, checkpoint.checkpoint_id,
                     args.replicate)
    concurrency = args.max_concurrent or max(args.batch_size * args.group_size + 1,
                                             args.batch_size * args.group_size * 5 // 4)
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
        "val_max_turns_per_trajectory": eval_options["max_turns_per_trajectory"],
        "val_trajectory_timeout_seconds": eval_options["trajectory_timeout_seconds"],
        "load_weights_only": True,
    }
    request = {"kind": "train", "bench_id": bench_id, "model": model,
               "source_training_id": args.source_training_id,
               "checkpoint_id": checkpoint.checkpoint_id,
               "options": options, "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing league v5 pilot:", record["run_id"],
              links.training(record["run_id"]))
        return record["run_id"]
    receipt = client.rl.train(
        bench_id=bench_id, base_model_slug=model,
        parent_checkpoint_id=checkpoint.checkpoint_id, options=options,
        display_name=f"8-ball league v5 {model.split('/')[-1]} prompt pilot ({args.steps} steps)",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Pilot training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)
    return receipt.training_run_id


def status(client: Client, links: PlatformLinks) -> None:
    data = read_state()
    if not data.get("operations"):
        print("No league v5 Trajectory operations recorded.")
        return
    project = project_id(client)
    for key, bench_id in data.get("specs", {}).items():
        readiness = client.specs.retrieve_readiness(bench_id)
        print("Spec", key[:12], bench_id, "ready", readiness.ready,
              links.spec(project, bench_id))
    for record in data["operations"].values():
        request = record["request"]
        kind = request["kind"]
        if kind == "upload" and not record.get("bench_id"):
            print("Upload", record.get("operation_id", "pending"))
        elif kind == "diagnose":
            diagnostic_id = record.get("diagnostic_id")
            if not diagnostic_id:
                print("Diagnostic receipt missing", request["episode_id"])
                continue
            result = client.diagnostics.get_status(diagnostic_id)
            print("Diagnostic", diagnostic_id, "seat", request["episode_id"], result.status)
            if result.status in {"completed", "failed", "cancelled"}:
                report = client.diagnostics.get_diagnostics(diagnostic_id)
                print("  grades", [(item.status, item.termination_reason, item.reward)
                                   for item in report.tasks])
        elif kind == "baseline" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print("Baseline", run_id, run.status, "mean", run.reward_mean,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  "remaining", progress.remaining_rollouts,
                  links.evaluation(run_id))
        elif kind == "train" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Pilot", run_id, run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), "failure", run.failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "upload", "diagnose", "baseline", "train", "status"))
    parser.add_argument("--model", default="35b", help="35b, 27b, or 4b")
    parser.add_argument("--opponent", choices=("frozen", "physics"), default="frozen")
    parser.add_argument("--deployment-id", help="Frozen v4 opponent deployment; required except for status")
    parser.add_argument("--search-simulations", type=int, default=24)
    parser.add_argument("--episode-id", type=int, default=0)
    parser.add_argument("--source-training-id")
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--val-interval", type=int, default=10)
    parser.add_argument("--val-tasks", type=int, default=4)
    parser.add_argument("--wait-seconds", type=int, default=45)
    parser.add_argument("--replicate", default="primary")
    args = parser.parse_args()
    if args.command == "plan":
        configuration = spec_request(args, current_digest())
        print(json.dumps(configuration, indent=2))
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        status(client, links)
        return
    digest = current_digest()
    spec_request(args, digest)  # validate opponent configuration before any cloud call
    if args.command == "upload":
        if not 0 < args.wait_seconds <= 60:
            raise ValueError("--wait-seconds must be 1..60")
        upload(client, links, args)
    elif args.command == "diagnose":
        diagnose(client, args, digest)
    else:
        bench_id = uploaded_spec(client, args, digest)
        if args.command == "baseline":
            baseline(client, links, args, bench_id)
        else:
            train(client, links, args, bench_id, digest)


if __name__ == "__main__":
    main()
