"""Upload, diagnose, evaluate, and train the 8-ball Trajectory spec.

Run `uv run python trajectory_run.py --help`. Remote commands require `tj login`
or TRAJECTORY_API_KEY. Nothing starts a paid run merely by importing this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from trajectory import BenchmarkSpec, Client, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
STATE = ROOT / ".trajectory-state.json"
PROJECT = "eight-ball-shot-selection"
SPEC = "eight-ball-shot-selection-v1"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
OPTIONS = {"reasoning_effort": "off", "max_output_tokens_per_turn": 128}


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**kwargs: str) -> None:
    data = state()
    data.update(kwargs)
    STATE.write_text(json.dumps(data, indent=2) + "\n")


def project_id(client: Client) -> str:
    current = state().get("project_id")
    if current:
        return current
    for project in client.projects.list(search=PROJECT).items:
        if project.name == PROJECT:
            save(project_id=project.agent_id)
            return project.agent_id
    project = client.projects.create(
        name=PROJECT,
        description="Small-model shot selection under simplified 8-ball rules and risk estimates.",
    )
    save(project_id=project.agent_id)
    return project.agent_id


def task(index: int, *, runtime: bool = False) -> TaskSpec:
    data = dict(
        name=f"shot-{index:03d}",
        split="train" if index < 64 else "test",
        run_command=f"python -u /app/harness.py --task-id {index}",
        tags=["8-ball", "shot-selection"],
    )
    if runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["models", "diagnose", "upload", "eval", "train", "checkpoint-eval", "status"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=3, help="Training optimizer steps")
    args = parser.parse_args()
    client = Client()
    links = PlatformLinks.from_client(client)

    if args.command == "models":
        for model in client.rl.list_models().items:
            print(model.base_model_slug, model.model_name, model.pricing.input, model.pricing.output)
        return

    if args.command == "diagnose":
        pid = project_id(client)
        result = start_task_diagnostic(
            client, task(0, runtime=True), agent_id=pid, root=RUNTIME,
            base_model_slug=args.model, options=OPTIONS,
        )
        did = result.benchmark_diagnostic_id
        save(diagnostic_id=did)
        print("Diagnostic started:", did)
        print("Run status with: uv run python trajectory_run.py status")
        return

    if args.command == "upload":
        pid = project_id(client)
        spec = BenchmarkSpec(
            name=SPEC,
            description="80 deterministic shot-choice tasks; 64 train, 16 held out. Approximate strategy reward.",
            runtime=DockerfileBuild("Dockerfile"),
            tasks=[task(i) for i in range(80)],
        )
        result = push(client, spec, agent_id=pid, root=RUNTIME, build_images=True)
        save(bench_id=result.bench_id)
        readiness = client.specs.retrieve_readiness(result.bench_id)
        print("Spec:", result.bench_id, links.spec(pid, result.bench_id))
        print("Ready:", readiness.ready)
        if not readiness.ready:
            raise RuntimeError(
                f"Spec is not ready: missing secrets {readiness.missing_secret_names}; "
                f"unready images {readiness.unready_task_image_counts}"
            )
        return

    bench_id = state().get("bench_id")
    if args.command in {"eval", "train", "checkpoint-eval"} and not bench_id:
        parser.error("No uploaded spec ID. Run 'upload' first.")

    if args.command == "eval":
        run = client.evals.create(
            bench_id=bench_id, base_model_slug=args.model, task_split="test",
            options=OPTIONS, display_name="8-ball held-out baseline",
            idempotency_key=str(uuid4()),
        )
        save(eval_id=run.eval_run_id)
        print("Evaluation started:", run.eval_run_id, links.evaluation(run.eval_run_id))
        return

    if args.command == "train":
        if args.steps < 1:
            parser.error("--steps must be positive")
        available = {m.base_model_slug for m in client.rl.list_models().items}
        if args.model not in available:
            parser.error(f"Model {args.model} is not in the training catalog")
        run = client.rl.train(
            bench_id=bench_id, base_model_slug=args.model,
            options={**OPTIONS, "num_steps": args.steps, "batch_size": 4,
                     "group_size": 4, "val_num_tasks": 16,
                     "max_concurrent_trajectories": 16},
            display_name="8-ball shot-selection training",
            idempotency_key=str(uuid4()),
        )
        save(training_id=run.training_run_id)
        print("Training started:", run.training_run_id, links.training(run.training_run_id))
        return

    if args.command == "checkpoint-eval":
        training_id = state().get("training_id")
        if not training_id:
            parser.error("No training run ID. Run 'train' first.")
        checkpoints = client.rl.checkpoints.list(training_id)
        if not checkpoints:
            parser.error("Training has no checkpoint yet.")
        checkpoint = max(checkpoints, key=lambda item: item.step_index)
        run = client.evals.create(
            bench_id=bench_id, parent_checkpoint_id=checkpoint.checkpoint_id,
            base_model_slug=checkpoint.base_model_slug, task_split="test",
            options=OPTIONS, display_name="8-ball held-out checkpoint",
            idempotency_key=str(uuid4()),
        )
        save(checkpoint_eval_id=run.eval_run_id)
        print("Checkpoint evaluation started:", run.eval_run_id, links.evaluation(run.eval_run_id))
        return

    saved = state()
    if did := saved.get("diagnostic_id"):
        status = client.diagnostics.get_status(did)
        print("Diagnostic:", did, status.status)
        if status.status in {"completed", "failed", "cancelled"}:
            report = client.diagnostics.get_diagnostics(did)
            for item in report.tasks:
                print(" ", item.task_id, item.status, item.termination_reason, item.reward, item.failure)
    if eid := saved.get("eval_id"):
        result = client.evals.runs.retrieve(eid)
        print("Evaluation:", eid, result.status, "mean reward:", result.reward_mean, links.evaluation(eid))
    if eid := saved.get("checkpoint_eval_id"):
        result = client.evals.runs.retrieve(eid)
        print("Checkpoint evaluation:", eid, result.status, "mean reward:", result.reward_mean,
              links.evaluation(eid))
    if rid := saved.get("training_id"):
        result = client.rl.runs.retrieve(rid)
        progress = client.rl.runs.progress(rid)
        print("Training:", rid, result.status, progress.completed_steps, "/", progress.total_steps,
              links.training(rid))


if __name__ == "__main__":
    main()
