"""Manage the strategic full-game candidate in Trajectory.

``plan`` is offline. Every other command checks the sf-hackathon organization.
Cloud submissions occur only for the explicitly requested upload, diagnose,
baseline, train, or checkpoint-eval command. Training requires ten clean
native diagnostics and a complete source-checkpoint baseline on this exact
immutable spec. Each command saves a deterministic idempotency key locally.

Suggested sequence (pass the same spec flags to every command):
    uv run python league_v9_run.py plan --stage pilot
    uv run python league_v9_run.py upload
    uv run python league_v9_run.py diagnose --all
    uv run python league_v9_run.py status
    uv run python league_v9_run.py baseline --source-training-id trn_... --source-checkpoint-id cpt_...
    uv run python league_v9_run.py train --stage pilot --source-training-id trn_... --source-checkpoint-id cpt_...
    uv run python league_v9_run.py checkpoint-eval --training-id trn_... --checkpoint-id cpt_...
    uv run python league_v9_run.py checkpoint-eval --training-id trn_SFT --checkpoint-id cpt_SFT \
        --existing-bench-id bm_... --expected-runtime-id rt_...

``--stage pilot`` defaults to 20 steps at 1e-5; ``--stage long`` defaults to
200 steps at 5e-6. Both start from explicit weights with a fresh optimizer.
Override steps, learning rate, schedule, validation count, or interval explicitly.
The CLI cannot enforce a dollar cap; inspect pilot cost before a long stage.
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

from league_v9.packaging import stage_runtime
from league_v9.spec import (
    DEFAULT_CHAMPION_DEPLOYMENT,
    DEFAULT_STEP49_DEPLOYMENT,
    DEFAULT_STEP150_DEPLOYMENT,
    TEST_GAMES,
    TRAIN_GAMES,
    build_spec,
    opponent_for_episode,
    task_spec,
)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-league-v9-state.json"
ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
MAX_SHOTS = 80
TURN_TOKENS = 1024
TRAJECTORY_TOKENS = MAX_SHOTS * TURN_TOKENS
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": TURN_TOKENS,
    "max_output_tokens_per_trajectory": TRAJECTORY_TOKENS,
    "max_turns_per_trajectory": 200,
    "trajectory_timeout_seconds": 7200,
}
STAGES = {
    "pilot": {"steps": 20, "learning_rate": 1e-5,
              "warmup_steps": 3, "hold_steps": 12, "val_interval": 5},
    "long": {"steps": 200, "learning_rate": 5e-6,
             "warmup_steps": 10, "hold_steps": 100, "val_interval": 25},
}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"operations": {}, "specs": {}}


def write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def request_key(request: dict) -> str:
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    key = request_key(request)
    state = read_state()
    operations = state.setdefault("operations", {})
    if key not in operations:
        operations[key] = {"request": request,
                           "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-league-v9:" + key))}
        write_state(state)
    return key, operations[key]


def update(key: str, **values: object) -> dict:
    state = read_state()
    record = state["operations"][key]
    record.update(values)
    write_state(state)
    return record


def checked_client() -> Client:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}; got {organization}")
    return client


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT).items
               if item.name == PROJECT]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {PROJECT} project; found {len(matches)}")
    return matches[0].agent_id


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def spec_config(args: argparse.Namespace, digest: str) -> dict:
    # Building the manifest validates all IDs and counts, including a reduced smoke spec.
    build_spec(train_games=args.train_games, test_games=args.test_games,
               step49_deployment_id=args.step49_deployment_id,
               step150_deployment_id=args.step150_deployment_id,
               champion_deployment_id=args.champion_deployment_id,
               search_simulations=args.search_simulations)
    return {"runtime_digest": digest, "train_games": args.train_games,
            "test_games": args.test_games,
            "step49_deployment_id": args.step49_deployment_id,
            "step150_deployment_id": args.step150_deployment_id,
            "champion_deployment_id": args.champion_deployment_id,
            "search_simulations": args.search_simulations}


def current_spec_key(args: argparse.Namespace) -> str:
    with tempfile.TemporaryDirectory(prefix="pool-league-v9-") as directory:
        return request_key(spec_config(args, runtime_digest(stage_runtime(directory))))


def uploaded_spec(args: argparse.Namespace, client: Client) -> str:
    bench_id = read_state().get("specs", {}).get(current_spec_key(args))
    if not bench_id:
        raise RuntimeError("Upload this exact v9 runtime and task configuration first")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Uploaded spec {bench_id} is not ready")
    return bench_id


def existing_test_spec(client: Client, bench_id: str, runtime_id: str) -> str:
    """Select a frozen league-v9 test spec without rebuilding its runtime."""
    if not bench_id or not runtime_id:
        raise ValueError("Pass both --existing-bench-id and --expected-runtime-id")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Existing league-v9 spec {bench_id} is not ready")
    from league_v9_report import task_map
    _, actual_runtime_id = task_map(client, bench_id)
    if actual_runtime_id != runtime_id:
        raise RuntimeError(
            f"Existing league-v9 test runtime {actual_runtime_id} differs from {runtime_id}"
        )
    return bench_id


def verified_checkpoint(client: Client, *, project: str, training_id: str,
                        checkpoint_id: str, expected_bench_id: str | None = None):
    if not training_id or not checkpoint_id:
        raise ValueError("Specify both the source training run and committed checkpoint")
    run = client.rl.runs.retrieve(training_id)
    if run.agent_id != project:
        raise RuntimeError(f"Source run {training_id} belongs to {run.agent_id}, not {project}")
    if run.base_model_slug != MODEL:
        raise RuntimeError(f"Source run {training_id} used {run.base_model_slug}, not {MODEL}")
    if run.status not in {"succeeded", "running", "cancelled"}:
        raise RuntimeError(f"Source run {training_id} is {run.status}")
    if expected_bench_id is not None and run.bench_id != expected_bench_id:
        raise RuntimeError(f"Source run {training_id} used spec {run.bench_id}, not {expected_bench_id}")
    checkpoint = next((item for item in client.rl.checkpoints.list(training_id)
                       if item.checkpoint_id == checkpoint_id), None)
    if checkpoint is None:
        raise RuntimeError(f"Checkpoint {checkpoint_id} is not in run {training_id}")
    if checkpoint.training_run_id != training_id or checkpoint.base_model_slug != MODEL:
        raise RuntimeError(f"Checkpoint {checkpoint_id} has a mismatched source or model")
    if not checkpoint.is_deployable:
        raise RuntimeError(f"Checkpoint {checkpoint_id} is not committed/deployable")
    return checkpoint


def diagnostic_episode(args: argparse.Namespace, split: str, opponent: str,
                       seat: int) -> int | None:
    if seat not in (0, 1):
        raise ValueError("Seat must be 0 or 1")
    if split == "test" and opponent != "step49":
        raise ValueError("Held-out games always use the step49 opponent")
    count = args.train_games if split == "train" else args.test_games
    return next((episode for episode in range(seat, count, 2)
                 if opponent_for_episode(episode, split) == opponent),
                None)


def required_diagnostics(args: argparse.Namespace) -> list[tuple[str, str, int, int]]:
    cases = [("train", opponent, seat)
             for opponent in ("step49", "step150", "champion", "physics")
             for seat in (0, 1)] + [("test", "step49", seat) for seat in (0, 1)]
    result = []
    for split, opponent, seat in cases:
        episode = diagnostic_episode(args, split, opponent, seat)
        if episode is None:
            raise RuntimeError(f"Spec has no {split} {opponent} seat-{seat} diagnostic task")
        result.append((split, opponent, seat, episode))
    return result


def do_upload(client: Client, links: PlatformLinks, args: argparse.Namespace) -> None:
    project = project_id(client)
    with tempfile.TemporaryDirectory(prefix="pool-league-v9-") as directory:
        root = stage_runtime(directory)
        configuration = spec_config(args, runtime_digest(root))
        spec_key = request_key(configuration)
        key, record = reserve({"kind": "upload", "project": project, "spec": configuration})
        if record.get("bench_id"):
            bench_id = record["bench_id"]
        else:
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                manifest = build_spec(train_games=args.train_games, test_games=args.test_games,
                                      step49_deployment_id=args.step49_deployment_id,
                                      step150_deployment_id=args.step150_deployment_id,
                                      champion_deployment_id=args.champion_deployment_id,
                                      search_simulations=args.search_simulations)
                operation = start_push(client, manifest, agent_id=project, root=root,
                                       build_images=True,
                                       idempotency_key=record["idempotency_key"])
                update(key, operation_id=operation.id)
                print("Upload operation:", operation.id, flush=True)
            result = operation.result(timeout=45 * 60)
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError(f"Upload ended without a spec ID: {result.status}")
            update(key, bench_id=bench_id)
        state = read_state()
        state.setdefault("specs", {})[spec_key] = bench_id
        write_state(state)
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Spec {bench_id} is not ready")
        print("Ready spec:", bench_id, links.spec(project, bench_id), flush=True)


def do_diagnose(client: Client, args: argparse.Namespace) -> None:
    project = project_id(client)
    cases = (required_diagnostics(args) if args.all else
             [(args.split, args.opponent, args.seat,
               diagnostic_episode(args, args.split, args.opponent, args.seat))])
    if any(episode is None for _, _, _, episode in cases):
        raise ValueError("No task matches this split, opponent, and seat in the selected spec")
    with tempfile.TemporaryDirectory(prefix="pool-league-v9-") as directory:
        root = stage_runtime(directory)
        configuration = spec_config(args, runtime_digest(root))
        for split, opponent, seat, episode in cases:
            request = {"kind": "diagnose", "spec": configuration, "model": MODEL,
                       "split": split, "opponent": opponent, "seat": seat,
                       "episode_id": episode, "options": INFERENCE,
                       "replicate": args.replicate}
            key, record = reserve(request)
            if record.get("diagnostic_id"):
                print("Existing diagnostic:", split, opponent, seat,
                      record["diagnostic_id"], flush=True)
                continue
            if record.get("submitted"):
                raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retrying")
            task = task_spec(episode, split,
                             step49_deployment_id=args.step49_deployment_id,
                             step150_deployment_id=args.step150_deployment_id,
                             champion_deployment_id=args.champion_deployment_id,
                             search_simulations=args.search_simulations)
            task.runtime = DockerfileBuild("Dockerfile")
            # start_task_diagnostic has no idempotency key. A lost receipt is
            # deliberately held for manual reconciliation instead of re-submitted.
            update(key, submitted=True)
            try:
                receipt = start_task_diagnostic(client, task, agent_id=project, root=root,
                                                base_model_slug=MODEL, options=INFERENCE)
            except RateLimitError as exc:
                # The API explicitly rejected this submission before creating
                # an evaluation. Keep other ambiguous failures held for manual
                # reconciliation, but allow a later retry after this 429.
                if "concurrency_limit_exceeded" in str(exc):
                    update(key, submitted=False, last_error="concurrency_limit_exceeded")
                raise
            update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
            print("Diagnostic submitted:", split, opponent, seat,
                  receipt.benchmark_diagnostic_id, flush=True)


def native_diagnostic(client: Client, diagnostic_id: str) -> bool:
    status = client.diagnostics.get_status(diagnostic_id)
    if status.status != "completed":
        return False
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    return not report.failure and bool(report.tasks) and all(
        task.status == "completed" and task.termination_reason == "ENV_DONE"
        and task.reward is not None for task in report.tasks)


def require_diagnostics(client: Client, args: argparse.Namespace,
                        *, include_train: bool) -> None:
    spec_key = current_spec_key(args)
    records = read_state().get("operations", {}).values()
    cases = required_diagnostics(args) if include_train else [
        ("test", "step49", seat, diagnostic_episode(args, "test", "step49", seat))
        for seat in (0, 1)]
    for split, opponent, seat, episode in cases:
        matches = [item for item in records if item["request"].get("kind") == "diagnose"
                   and request_key(item["request"]["spec"]) == spec_key
                   and item["request"]["model"] == MODEL
                   and item["request"]["split"] == split
                   and item["request"]["episode_id"] == episode
                   and item["request"]["options"] == INFERENCE
                   and item.get("diagnostic_id")]
        if not any(native_diagnostic(client, item["diagnostic_id"]) for item in matches):
            raise RuntimeError(f"Need clean native diagnostic: {split} {opponent} seat {seat}")


def start_eval(client: Client, links: PlatformLinks, *, bench_id: str, project: str,
               checkpoint_id: str, replicate: str, label: str) -> str:
    request = {"kind": "eval", "project": project, "bench_id": bench_id,
               "model": MODEL, "checkpoint_id": checkpoint_id,
               "options": INFERENCE, "replicate": replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        run_id = record["run_id"]
        print("Existing evaluation:", run_id, links.evaluation(run_id), flush=True)
        return run_id
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=MODEL, task_split="test",
        options=INFERENCE, parent_checkpoint_id=checkpoint_id,
        display_name=f"8-ball strategic league v9 {label}",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def require_baseline(client: Client, *, bench_id: str, project: str,
                     checkpoint_id: str, test_games: int,
                     replicate: str) -> str:
    request = {"kind": "eval", "project": project, "bench_id": bench_id,
               "model": MODEL, "checkpoint_id": checkpoint_id,
               "options": INFERENCE, "replicate": replicate}
    record = read_state().get("operations", {}).get(request_key(request), {})
    run_id = record.get("run_id")
    if not run_id:
        raise RuntimeError("Run baseline for this exact checkpoint and spec first")
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (run.agent_id != project or run.bench_id != bench_id or
            run.base_model_slug != MODEL or run.parent_checkpoint_id != checkpoint_id or
            run.status != "completed" or run.total_rollouts != test_games or
            progress.total_rollouts != test_games or progress.remaining_rollouts != 0 or
            not live or live.scored_rollouts != test_games or
            live.failed_rollouts or live.cancelled_rollouts):
        raise RuntimeError(f"Baseline {run_id} did not cleanly score all {test_games} games")
    for field, requested in INFERENCE.items():
        if getattr(run.options, field) != requested:
            raise RuntimeError(f"Baseline {run_id} changed inference option {field}")
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if (len(rewards) != test_games or
            len({item.task_id for item in rewards}) != test_games or
            len({item.trajectory_id for item in rewards}) != test_games):
        raise RuntimeError(f"Baseline {run_id} lacks one native reward per held-out task")
    episodes = set()
    for item in rewards:
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        components = [component for component in trajectory.reward_components or []
                      if component.name == "league_v9_reward"]
        if (trajectory.status != "completed" or
                trajectory.termination_reason != "ENV_DONE" or
                len(components) != 1 or not components[0].explanation or
                components[0].value != item.reward):
            raise RuntimeError(f"Baseline {run_id} has a non-native game: {item.trajectory_id}")
        summary = json.loads(components[0].explanation)
        if (summary.get("split") != "test" or
                summary.get("termination_reason") != "ENV_DONE" or
                summary.get("reward") != item.reward or
                summary.get("episode_id") not in range(test_games) or
                summary.get("actor_seat") != summary["episode_id"] % 2):
            raise RuntimeError(f"Baseline {run_id} has a mismatched native game: {item.trajectory_id}")
        episodes.add(summary["episode_id"])
    if episodes != set(range(test_games)):
        raise RuntimeError(f"Baseline {run_id} lacks the complete paired opening set")
    return run_id


def train_options(args: argparse.Namespace) -> dict:
    defaults = STAGES[args.stage]
    values = {key: getattr(args, key) if getattr(args, key) is not None else default
              for key, default in defaults.items()}
    if values["steps"] < 1 or not 1e-8 <= values["learning_rate"] <= 1e-2:
        raise ValueError("Steps must be positive and learning rate within SDK bounds")
    if (values["warmup_steps"] < 0 or values["hold_steps"] < 0 or
            values["val_interval"] < 1):
        raise ValueError("Warmup/hold must be nonnegative and validation interval positive")
    if args.val_tasks < 1 or args.val_tasks > args.test_games:
        raise ValueError("Validation task count must fit within the held-out split")
    if args.batch_size < 1 or args.group_size < 2 or \
            args.max_concurrent <= args.batch_size * args.group_size:
        raise ValueError("Use batch >=1, group >=2, and concurrency > batch × group")
    return {
        **INFERENCE, "temperature": 1.0,
        "algorithm": "gspo", "num_steps": values["steps"],
        "batch_size": args.batch_size, "group_size": args.group_size,
        "max_concurrent_trajectories": args.max_concurrent,
        "learning_rate": values["learning_rate"],
        "lr_warmup_steps": values["warmup_steps"],
        "lr_hold_steps": values["hold_steps"],
        "val_interval_steps": values["val_interval"],
        "val_num_tasks": args.val_tasks,
        "val_reasoning_effort": INFERENCE["reasoning_effort"],
        "val_temperature": INFERENCE["temperature"],
        "val_max_output_tokens_per_turn": INFERENCE["max_output_tokens_per_turn"],
        "val_max_output_tokens_per_trajectory": INFERENCE["max_output_tokens_per_trajectory"],
        "val_max_turns_per_trajectory": INFERENCE["max_turns_per_trajectory"],
        "val_trajectory_timeout_seconds": INFERENCE["trajectory_timeout_seconds"],
        "load_weights_only": True,
    }


def do_train(client: Client, links: PlatformLinks, args: argparse.Namespace,
             bench_id: str, project: str) -> None:
    if args.train_games != TRAIN_GAMES or args.test_games != TEST_GAMES:
        raise ValueError("Training requires the full 1,000/80 frozen v9 split")
    options = train_options(args)
    checkpoint = verified_checkpoint(client, project=project,
                                     training_id=args.source_training_id,
                                     checkpoint_id=args.source_checkpoint_id)
    require_diagnostics(client, args, include_train=True)
    baseline = require_baseline(client, bench_id=bench_id, project=project,
                                checkpoint_id=checkpoint.checkpoint_id,
                                test_games=args.test_games, replicate=args.replicate)
    request = {"kind": "train", "project": project, "bench_id": bench_id,
               "model": MODEL, "source_training_id": args.source_training_id,
               "checkpoint_id": checkpoint.checkpoint_id, "baseline_id": baseline,
               "options": options, "replicate": args.replicate}
    key, record = reserve(request)
    if record.get("run_id"):
        run_id = record["run_id"]
        print("Existing training:", run_id, links.training(run_id), flush=True)
        return
    receipt = client.rl.train(
        bench_id=bench_id, base_model_slug=MODEL,
        parent_checkpoint_id=checkpoint.checkpoint_id, options=options,
        display_name=f"8-ball strategic league v9 {args.stage} {options['num_steps']} steps",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)


def do_status(client: Client, links: PlatformLinks) -> None:
    state = read_state()
    if not state.get("operations"):
        print("No v9 operations recorded")
        return
    project = project_id(client)
    for spec_key, bench_id in state.get("specs", {}).items():
        ready = client.specs.retrieve_readiness(bench_id).ready
        print("Spec", spec_key[:12], bench_id, "ready", ready,
              links.spec(project, bench_id))
    for record in state["operations"].values():
        request = record["request"]
        kind = request["kind"]
        if kind == "upload" and not record.get("bench_id"):
            print("Upload", record.get("operation_id", "receipt pending"))
        elif kind == "diagnose":
            diagnostic_id = record.get("diagnostic_id")
            status = (client.diagnostics.get_status(diagnostic_id).status
                      if diagnostic_id else "receipt pending")
            print("Diagnostic", request["split"], request["opponent"],
                  request["seat"], diagnostic_id, status,
                  "native", native_diagnostic(client, diagnostic_id) if diagnostic_id
                  and status == "completed" else None)
        elif kind == "eval" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print("Evaluation", run_id, run.status, "mean", run.reward_mean,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  links.evaluation(run_id))
        elif kind == "train" and record.get("run_id"):
            run_id = record["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), "failure", run.failure)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=("plan", "upload", "diagnose", "baseline",
                                            "train", "checkpoint-eval", "status"))
    result.add_argument("--train-games", type=int, default=TRAIN_GAMES)
    result.add_argument("--test-games", type=int, default=TEST_GAMES)
    result.add_argument("--step49-deployment-id", default=DEFAULT_STEP49_DEPLOYMENT)
    result.add_argument("--step150-deployment-id", default=DEFAULT_STEP150_DEPLOYMENT)
    result.add_argument("--champion-deployment-id", default=DEFAULT_CHAMPION_DEPLOYMENT)
    result.add_argument("--search-simulations", type=int, default=24)
    result.add_argument("--split", choices=("train", "test"), default="test")
    result.add_argument("--opponent", choices=("step49", "step150", "champion", "physics"),
                        default="step49")
    result.add_argument("--seat", type=int, choices=(0, 1), default=0)
    result.add_argument("--all", action="store_true", help="Diagnose eight train and two test cases")
    result.add_argument("--source-training-id")
    result.add_argument("--source-checkpoint-id")
    result.add_argument("--training-id")
    result.add_argument("--checkpoint-id")
    result.add_argument("--existing-bench-id",
                        help="Reuse an immutable v9 test benchmark for checkpoint-eval only")
    result.add_argument("--expected-runtime-id",
                        help="Frozen test runtime ID from the native baseline report")
    result.add_argument("--stage", choices=tuple(STAGES), default="pilot")
    result.add_argument("--steps", type=int)
    result.add_argument("--learning-rate", type=float)
    result.add_argument("--warmup-steps", type=int)
    result.add_argument("--hold-steps", type=int)
    result.add_argument("--val-interval", type=int)
    result.add_argument("--val-tasks", type=int, default=80)
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--group-size", type=int, default=8)
    result.add_argument("--max-concurrent", type=int, default=40)
    result.add_argument("--replicate", default="primary")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.existing_bench_id or args.expected_runtime_id:
        if (args.command != "checkpoint-eval" or
                not args.existing_bench_id or not args.expected_runtime_id):
            raise ValueError("--existing-bench-id and --expected-runtime-id are required together for checkpoint-eval only")
    if args.command == "plan":
        with tempfile.TemporaryDirectory(prefix="pool-league-v9-") as directory:
            configuration = spec_config(args, runtime_digest(stage_runtime(directory)))
        print(json.dumps({"organization": ORG, "project": PROJECT, "model": MODEL,
                          "spec_key": request_key(configuration),
                          "spec": configuration, "stage": args.stage,
                          "training_options": train_options(args)}, indent=2))
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        do_status(client, links)
        return
    if args.command == "upload":
        do_upload(client, links, args)
        return
    if args.command == "diagnose":
        do_diagnose(client, args)
        return
    project = project_id(client)
    bench_id = (existing_test_spec(client, args.existing_bench_id,
                                   args.expected_runtime_id)
                if args.existing_bench_id else uploaded_spec(args, client))
    if args.command == "baseline":
        checkpoint = verified_checkpoint(client, project=project,
                                         training_id=args.source_training_id,
                                         checkpoint_id=args.source_checkpoint_id)
        require_diagnostics(client, args, include_train=False)
        start_eval(client, links, bench_id=bench_id, project=project,
                   checkpoint_id=checkpoint.checkpoint_id, replicate=args.replicate,
                   label="incoming checkpoint baseline")
    elif args.command == "train":
        do_train(client, links, args, bench_id, project)
    elif args.command == "checkpoint-eval":
        checkpoint = verified_checkpoint(client, project=project,
                                         training_id=args.training_id,
                                         checkpoint_id=args.checkpoint_id)
        if args.existing_bench_id:
            from sft_promotion_budget import check_budget
            print("SFT promotion cost gate:", json.dumps(check_budget(
                client, "league", args.training_id, args.checkpoint_id),
                sort_keys=True), flush=True)
        start_eval(client, links, bench_id=bench_id, project=project,
                   checkpoint_id=checkpoint.checkpoint_id, replicate=args.replicate,
                   label=f"checkpoint step {checkpoint.step_index} held-out games")


if __name__ == "__main__":
    main()
