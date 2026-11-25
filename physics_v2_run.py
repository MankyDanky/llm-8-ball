"""Cloud Trajectory workflow for expanded-action 8-ball spec."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import uuid4

from trajectory import BenchmarkSpec, Client, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "physics_v2"
STATE = ROOT / ".trajectory-physics-v2-state.json"
PROJECT = "eight-ball-shot-selection"
SPEC = "eight-ball-physics-v2"
MODEL = "Qwen/Qwen3.5-4B"
OPTIONS = {"reasoning_effort": "off", "max_output_tokens_per_turn": 256,
           "max_output_tokens_per_trajectory": 320}


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**values: str) -> None:
    data = state()
    data.update(values)
    STATE.write_text(json.dumps(data, indent=2) + "\n")


def project_id(client: Client) -> str:
    current = state().get("project_id")
    if current:
        return current
    for candidate in client.projects.list(search=PROJECT).items:
        if candidate.name == PROJECT:
            save(project_id=candidate.agent_id)
            return candidate.agent_id
    raise RuntimeError("The sf-hackathon 8-ball project was not found")


def task(index: int, *, with_runtime: bool = False) -> TaskSpec:
    data = dict(
        name=f"expanded-shot-{index:03d}",
        split="train" if index < 96 else "test",
        run_command=f"python -u /app/harness.py --task-id {index}",
        tags=["8-ball", "physics", "continuous-action", "expanded-controls"],
    )
    if with_runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["diagnose", "upload", "eval", "train", "checkpoint-eval", "status"])
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    client = Client()
    links = PlatformLinks.from_client(client)

    if args.command == "diagnose":
        result = start_task_diagnostic(
            client, task(2, with_runtime=True), agent_id=project_id(client),
            root=RUNTIME, base_model_slug=MODEL, options=OPTIONS,
        )
        save(diagnostic_id=result.benchmark_diagnostic_id)
        print("Diagnostic submitted:", result.benchmark_diagnostic_id, flush=True)
        return

    if args.command == "upload":
        spec = BenchmarkSpec(
            name=SPEC,
            description="Continuous angle, power, spin and elevation; ball-in-hand placement, shot calls, break and open-table states; Pooltool event physics; 96 train and 24 held-out tasks.",
            runtime=DockerfileBuild("Dockerfile"),
            tasks=[task(i) for i in range(120)],
        )
        result = push(client, spec, agent_id=project_id(client), root=RUNTIME, build_images=True)
        save(bench_id=result.bench_id)
        print("Spec:", result.bench_id, links.spec(project_id(client), result.bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(result.bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Spec not ready: {readiness}")
        return

    saved = state()
    bench_id = saved.get("bench_id")
    if args.command in {"eval", "train", "checkpoint-eval"} and not bench_id:
        parser.error("Upload this spec first")

    if args.command == "eval":
        run = client.evals.create(
            bench_id=bench_id, base_model_slug=MODEL, task_split="test", options=OPTIONS,
            display_name="Expanded 8-ball baseline", idempotency_key=str(uuid4()),
        )
        save(eval_id=run.eval_run_id)
        print("Evaluation:", run.eval_run_id, links.evaluation(run.eval_run_id), flush=True)
        return

    if args.command == "train":
        if args.steps < 1:
            parser.error("--steps must be positive")
        run = client.rl.train(
            bench_id=bench_id, base_model_slug=MODEL,
            options={**OPTIONS, "num_steps": args.steps, "batch_size": 4, "group_size": 4,
                     "val_interval_steps": 5, "val_num_tasks": 24,
                     "max_concurrent_trajectories": 16},
            display_name="Expanded 8-ball continuous-shot training",
            idempotency_key=str(uuid4()),
        )
        save(training_id=run.training_run_id)
        print("Training:", run.training_run_id, links.training(run.training_run_id), flush=True)
        return

    if args.command == "checkpoint-eval":
        training_id = saved.get("training_id")
        if not training_id:
            parser.error("No training run")
        checkpoints = client.rl.checkpoints.list(training_id)
        if not checkpoints:
            parser.error("No checkpoint yet")
        checkpoint = max(checkpoints, key=lambda item: item.step_index)
        run = client.evals.create(
            bench_id=bench_id, parent_checkpoint_id=checkpoint.checkpoint_id,
            base_model_slug=checkpoint.base_model_slug, task_split="test", options=OPTIONS,
            display_name="Expanded 8-ball checkpoint evaluation", idempotency_key=str(uuid4()),
        )
        save(checkpoint_eval_id=run.eval_run_id)
        print("Checkpoint evaluation:", run.eval_run_id, links.evaluation(run.eval_run_id), flush=True)
        return

    if did := saved.get("diagnostic_id"):
        progress = client.diagnostics.get_status(did)
        print("Diagnostic:", did, progress.status)
        if progress.status in {"completed", "failed", "cancelled"}:
            report = client.diagnostics.get_diagnostics(did)
            print("Diagnostic eval:", links.evaluation(report.eval_run_id))
            for item in report.tasks:
                print(" ", item.status, item.termination_reason, item.reward, item.failure)
    if eid := saved.get("eval_id"):
        run = client.evals.runs.retrieve(eid)
        print("Baseline:", eid, run.status, run.reward_mean, links.evaluation(eid))
    if rid := saved.get("training_id"):
        run = client.rl.runs.retrieve(rid)
        progress = client.rl.runs.progress(rid)
        print("Training:", rid, run.status, progress.completed_steps, "/", progress.total_steps,
              links.training(rid), run.failure)
    if eid := saved.get("checkpoint_eval_id"):
        run = client.evals.runs.retrieve(eid)
        print("Checkpoint evaluation:", eid, run.status, run.reward_mean, links.evaluation(eid))


if __name__ == "__main__":
    main()
