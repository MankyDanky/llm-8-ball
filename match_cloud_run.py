"""Run full 8-ball matches against the trained Qwen bot on Trajectory.

Run: uv run python match_cloud_run.py secret|diagnose|upload|eval|status|report
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "match_cloud"
STATE = ROOT / ".trajectory-match-state.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
SPEC_NAME = "eight-ball-direct-match-vs-trained-qwen"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
OPTIONS = {
    "reasoning_effort": "minimal",
    "max_output_tokens_per_turn": 4096,
    "max_output_tokens_per_trajectory": 65536,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 1800,
    "val_max_concurrent_trajectories": 8,
    "temperature": 1.0,
    "top_p": 1.0,
}


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**items) -> None:
    current = state()
    current.update(items)
    STATE.write_text(json.dumps(current, indent=2) + "\n")


def prepare_runtime() -> None:
    for package, names in {
        "physics_v2": ("engine.py", "generate.py", "tasks.jsonl"),
        "play": ("server.py",),
    }.items():
        destination = RUNTIME / package
        destination.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, destination / name)


def task(seed: int, actor_seat: int, *, with_runtime: bool = False) -> TaskSpec:
    data = dict(
        name=f"match-seed-{seed:02d}-seat-{actor_seat}",
        split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={"POOL_MATCH_ORG_KEY": SecretRef(secret_ref=SECRET_NAME)},
        tags=["8-ball", "full-match", "trained-qwen-opponent"],
    )
    if with_runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def summarize_run(client: Client, run_id: str) -> dict:
    result = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    return {
        "run_id": run_id,
        "status": result.status,
        "reward_mean": result.reward_mean,
        "total": progress.total_rollouts,
        "scored": progress.live.scored_rollouts if progress.live else None,
        "failed": progress.live.failed_rollouts if progress.live else None,
        "remaining": progress.remaining_rollouts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["secret", "diagnose", "upload", "eval", "status", "report"])
    args = parser.parse_args()
    client = Client()
    links = PlatformLinks.from_client(client)

    if args.command == "secret":
        matches = list(client.secrets.list(search=SECRET_NAME))
        if not any(item.name == SECRET_NAME for item in matches):
            client.secrets.create(
                name=SECRET_NAME, value=client.api_key,
                description="Temporary organization key for fixed Qwen pool-match opponent",
            )
        save(secret_name=SECRET_NAME)
        print("Match credential is available as a Trajectory organization secret.")
        return

    if args.command in {"diagnose", "upload"}:
        prepare_runtime()
    if args.command == "diagnose":
        receipt = start_task_diagnostic(
            client, task(0, 0, with_runtime=True), agent_id=PROJECT_ID,
            root=RUNTIME, base_model_slug=MODELS["claude"],
            options={key: value for key, value in OPTIONS.items()
                     if not key.startswith("val_")},
        )
        save(diagnostic_id=receipt.benchmark_diagnostic_id)
        print("Diagnostic submitted:", receipt.benchmark_diagnostic_id, flush=True)
        return
    if args.command == "upload":
        spec = BenchmarkSpec(
            name=SPEC_NAME,
            description="Balanced full 8-ball matches against the trained Qwen 3.5 4B checkpoint, using the playable game's physics and rules. One actor model per evaluation; Qwen is a fixed deployed opponent.",
            runtime=DockerfileBuild("Dockerfile"),
            tasks=[task(seed, seat) for seed in range(20) for seat in (0, 1)],
        )
        receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME, build_images=True)
        save(bench_id=receipt.bench_id)
        print("Match spec:", receipt.bench_id, links.spec(PROJECT_ID, receipt.bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(receipt.bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Match spec is not ready: {readiness}")
        return

    saved = state()
    if args.command == "eval":
        if not saved.get("bench_id"):
            raise RuntimeError("Upload the match spec first")
        for name, slug in MODELS.items():
            key = f"{name}_eval_id"
            if key in saved:
                print(name, "already submitted:", saved[key], links.evaluation(saved[key]))
                continue
            receipt = client.evals.create(
                bench_id=saved["bench_id"], base_model_slug=slug,
                task_split="test", options=OPTIONS,
                display_name=f"8-ball match: {name} vs trained Qwen (40 games)",
                idempotency_key=str(uuid4()),
            )
            save(**{key: receipt.eval_run_id})
            print(name, "match eval:", receipt.eval_run_id,
                  links.evaluation(receipt.eval_run_id), flush=True)
        return

    if diagnostic_id := saved.get("diagnostic_id"):
        progress = client.diagnostics.get_status(diagnostic_id)
        print("Diagnostic:", diagnostic_id, progress.status)
        if progress.status in {"completed", "failed", "cancelled"}:
            report = client.diagnostics.get_diagnostics(diagnostic_id)
            for item in report.tasks:
                print(" ", item.status, item.termination_reason, item.reward, item.failure)
    for name in MODELS:
        if run_id := saved.get(f"{name}_eval_id"):
            print(name, json.dumps(summarize_run(client, run_id)))

    if args.command != "report":
        return
    for name in MODELS:
        run_id = saved.get(f"{name}_eval_id")
        if not run_id or client.evals.runs.retrieve(run_id).status != "completed":
            raise RuntimeError(f"{name} match run is not complete")
        rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
        counts = {"wins": 0, "draws": 0, "losses": 0}
        endings = {}
        summaries = []
        for item in rewards:
            counts[{1.0: "wins", 0.5: "draws", 0.0: "losses"}[item.reward]] += 1
            trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                       include_reward_components=True)
            component = next((part for part in trajectory.reward_components
                              if part.name == "match_result"), None)
            if component and component.explanation:
                summary = json.loads(component.explanation)
                summaries.append(summary)
                ending = summary["ending"]
                endings[ending] = endings.get(ending, 0) + 1
        print(name, "counts", counts, "endings", endings,
              "graded", len(rewards),
              "mean_shots", round(sum(item["shots"] for item in summaries) / len(summaries), 2),
              "open_table_finishes", sum(item["groups"] == ["open", "open"] for item in summaries),
              "actor_fouls", sum(item["actor_fouls"] for item in summaries),
              "qwen_fouls", sum(item["qwen_fouls"] for item in summaries),
              "link", links.evaluation(run_id))


if __name__ == "__main__":
    main()
