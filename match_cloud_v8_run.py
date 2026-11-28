"""Upload, diagnose, evaluate, and audit guarded paired league-prompt matches.

No command starts training. The spec pins the deployed step-49 Qwen checkpoint;
Claude and GPT are managed actors over the same 50 openings in both seats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from match_cloud_v4_run import summarize_matches


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "match_cloud_v8"
STATE = ROOT / ".trajectory-match-v8-state.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
ORG_KEY = "sf-hackathon"
SPEC_NAME = "eight-ball-v8-guarded-league-prompt-post-break-vs-trained-qwen"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
RACK_SEEDS = 50
GAME_COUNT = RACK_SEEDS * 2
OPTIONS = {
    "reasoning_effort": "minimal",
    "max_output_tokens_per_turn": 4096,
    "max_output_tokens_per_trajectory": 65536,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 1800,
    "val_max_concurrent_trajectories": 8,
    "temperature": 0.0,
    "top_p": 1.0,
}
PACKAGE_FILES = (
    ".dockerignore", "Dockerfile", "harness.py",
    "league_v4/__init__.py", "league_v4/harness.py",
    "league_v4/openings.jsonl", "league_v4/openings.py", "league_v4/opponents.py",
    "physics_v2/engine.py", "physics_v2/_v8_original_engine.py",
    "physics_v2/generate.py", "physics_v2/tasks.jsonl",
    "physics_v8/__init__.py", "physics_v8/guard.py",
    "physics_v3/__init__.py", "physics_v3/planner.py", "physics_v3/prompt.py",
    "physics_v3/schema.py", "play/server.py", "snapshots.jsonl", "snapshots.py",
)
# Hash of the named file hashes, sorted as compact JSON. This pins the exact
# runtime bytes across every deployment and model evaluation.
FROZEN_SHA256 = "192681b88d94d9041bd6f322980747c87a37d698a16f666468ce13d6c287da22"


def prepare_runtime() -> str:
    actual = {path.relative_to(RUNTIME).as_posix() for path in RUNTIME.rglob("*")
              if path.is_file() and path.name not in {"README.md", ".DS_Store"}
              and path.suffix != ".pyc"}
    if actual != set(PACKAGE_FILES):
        raise RuntimeError(f"Unexpected or missing runtime files: {sorted(actual ^ set(PACKAGE_FILES))}")
    hashes = {name: hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest()
              for name in PACKAGE_FILES}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    if digest != FROZEN_SHA256:
        raise RuntimeError(f"Frozen runtime changed: {digest} != {FROZEN_SHA256}")
    from match_cloud_v8.snapshots import verify_snapshots
    from league_v4.openings import verify_openings
    verify_snapshots()
    verify_openings()
    return digest


def task(seed: int, actor_seat: int, deployment_id: str,
         *, with_runtime: bool = False) -> TaskSpec:
    if not 0 <= seed < RACK_SEEDS or actor_seat not in (0, 1):
        raise ValueError("Expected a frozen rack seed and one of both seats")
    if not re.fullmatch(r"dpy_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Invalid Qwen deployment ID")
    if deployment_id != DEPLOYMENT_ID:
        raise ValueError("This v8 spec is pinned to the deployed step-49 Qwen checkpoint")
    data = dict(
        name=f"v8-guarded-league-prompt-seed-{seed:02d}-seat-{actor_seat}",
        split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  "POOL_BOT_DEPLOYMENT_ID": deployment_id},
        tags=["8-ball", "post-break-match", "league-v4-observation",
              "guarded-cushion-v8", "trained-qwen-opponent"],
    )
    if with_runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def key(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG_KEY}/{SPEC_NAME}/{FROZEN_SHA256}/{value}"))


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(saved: dict) -> None:
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    temporary.replace(STATE)


def require_identity(client: Client) -> None:
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {organization}")


def verify_diagnostics(client: Client, diagnostics: dict) -> None:
    if set(diagnostics) != {"0", "1"}:
        raise RuntimeError("Run both seat diagnostics before upload or evaluation")
    for seat in ("0", "1"):
        diagnostic_id = diagnostics[seat]
        status = client.diagnostics.get_status(diagnostic_id)
        if status.status != "completed":
            raise RuntimeError(f"Diagnostic seat {seat} is {status.status}")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if len(report.tasks) != 1:
            raise RuntimeError(f"Diagnostic seat {seat} has {len(report.tasks)} task results")
        result = report.tasks[0]
        if (result.status != "completed" or
                result.termination_reason != "ENV_DONE" or
                result.reward not in {0.0, 0.5, 1.0} or result.failure):
            raise RuntimeError(f"Diagnostic seat {seat} failed native grade: {result}")


def verify_spec(client: Client, bench_id: str, deployment_id: str) -> str:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"Wrong match spec: {spec.name}")
    expected = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
    seen = set()
    runtime_ids = set()
    for item in client.specs.tasks.list(bench_id):
        match = re.fullmatch(r"v8-guarded-league-prompt-seed-(\d{2})-seat-([01])", item.label)
        if not match:
            raise ValueError(f"Unexpected task label: {item.label}")
        identity = int(match[1]), int(match[2])
        if identity not in expected or identity in seen:
            raise ValueError(f"Repeated or invalid match identity: {identity}")
        if (item.split != "test" or
                item.run_command != f"python -u /app/harness.py --seed {identity[0]} --actor-seat {identity[1]}" or
                item.env_vars.get("POOL_BOT_DEPLOYMENT_ID") != deployment_id):
            raise ValueError(f"Wrong task mapping or deployment: {item.label}")
        seen.add(identity)
        runtime_ids.add(item.runtime_id)
    if seen != expected or len(runtime_ids) != 1:
        raise ValueError("Spec lacks exactly 100 paired games on one runtime")
    runtime_id = next(iter(runtime_ids))
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise ValueError("Spec has no verifiable runtime hash")
    return runtime[0].content_hash


def report_eval(client: Client, bench_id: str, deployment_id: str,
                run_id: str, model: str) -> dict:
    """Read every native grade; reject missing, failed, or mismatched games."""
    run = client.evals.runs.retrieve(run_id)
    if (run.status != "completed" or run.bench_id != bench_id or
            run.base_model_slug != MODELS[model] or
            run.task_selection.split != "test" or
            run.task_selection.selected_task_count != GAME_COUNT):
        raise ValueError(f"Evaluation {run_id} is not the complete expected match run")
    if {name: getattr(run.options, name) for name in OPTIONS} != OPTIONS:
        raise ValueError(f"Evaluation {run_id} changed match inference options")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or
            progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != GAME_COUNT or
            live.failed_rollouts != 0 or live.cancelled_rollouts != 0):
        raise ValueError(f"Evaluation {run_id} lacks {GAME_COUNT} scored games")
    runtime_hash = verify_spec(client, bench_id, deployment_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if len(rewards) != GAME_COUNT:
        raise ValueError(f"Evaluation {run_id} has {len(rewards)} native rewards")
    task_ids = {}
    for task_item in client.specs.tasks.list(bench_id):
        match = re.fullmatch(r"v8-guarded-league-prompt-seed-(\d{2})-seat-([01])",
                             task_item.label)
        if match is None:
            raise ValueError(f"Unexpected match task: {task_item.label}")
        task_ids[task_item.task_id] = int(match[1]), int(match[2])
    seen_tasks = set()
    rows = []
    for item in rewards:
        if item.task_id not in task_ids or item.task_id in seen_tasks:
            raise ValueError(f"Unexpected or repeated native reward in {run_id}")
        seen_tasks.add(item.task_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        if trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE":
            raise ValueError(f"Trajectory {item.trajectory_id} ended {trajectory.termination_reason}")
        components = [part for part in trajectory.reward_components
                      if part.name == "match_result"]
        if len(components) != 1 or not components[0].explanation or components[0].value != item.reward:
            raise ValueError(f"Trajectory {item.trajectory_id} lacks one matching native grade")
        summary = json.loads(components[0].explanation)
        if (summary.get("seed"), summary.get("actor_seat")) != task_ids[item.task_id]:
            raise ValueError(f"Trajectory {item.trajectory_id} summary differs from task identity")
        rows.append((item.reward, summary))
    summary = summarize_matches(rows)
    if abs(run.reward_mean - summary["actor_match_score"]) > 0.0001:
        raise ValueError(f"Evaluation {run_id} native mean disagrees with game results")
    interval = summary["rack_bootstrap_95_percent_interval"]
    return {
        "eval_id": run_id, "bench_id": bench_id, "runtime_hash": runtime_hash,
        "deployment_id": deployment_id, "opponent_model": MODELS[model],
        "games": GAME_COUNT, "qwen_wins": summary["qwen_wins"],
        "opponent_wins": summary["actor_wins"], "draws": summary["draws"],
        "qwen_match_score": round(1.0 - summary["actor_match_score"], 4),
        "qwen_rack_bootstrap_95_percent_interval": [round(1.0 - interval[1], 4),
                                                      round(1.0 - interval[0], 4)],
        "details": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "diagnose", "upload", "eval", "status", "report"))
    parser.add_argument("--deployment-id", default=DEPLOYMENT_ID,
                        help="Fixed deployed step-49 Qwen checkpoint")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--seat", type=int, choices=(0, 1),
                        help="For diagnostics, submit one seat; default: both")
    args = parser.parse_args()
    if args.command == "check":
        print("Frozen runtime SHA-256:", prepare_runtime())
        return
    if args.deployment_id != DEPLOYMENT_ID:
        parser.error("Only the pinned step-49 Qwen deployment is valid for this spec")
    digest = prepare_runtime()
    saved = state()
    if saved and saved.get("runtime_sha256") != digest:
        raise RuntimeError("State belongs to a different runtime")
    saved.setdefault("runtime_sha256", digest)
    entry = saved.setdefault("deployments", {}).setdefault(args.deployment_id, {})

    client = Client()
    require_identity(client)
    links = PlatformLinks.from_client(client)

    if args.command == "diagnose":
        diagnostics = entry.setdefault("diagnostics", {})
        for seat in ((args.seat,) if args.seat is not None else (0, 1)):
            if str(seat) not in diagnostics:
                receipt = start_task_diagnostic(
                    client, task(0, seat, args.deployment_id, with_runtime=True),
                    agent_id=PROJECT_ID, root=RUNTIME, base_model_slug=MODELS["claude"],
                    options={name: value for name, value in OPTIONS.items()
                             if not name.startswith("val_")},
                )
                diagnostics[str(seat)] = receipt.benchmark_diagnostic_id
                save(saved)
            print("Diagnostic seat", seat, diagnostics[str(seat)], flush=True)
        return

    if args.command == "upload":
        verify_diagnostics(client, entry.get("diagnostics", {}))
        if not entry.get("bench_id"):
            spec = BenchmarkSpec(
                name=SPEC_NAME,
                description=("100 paired post-break 8-ball games from 50 frozen legal-break "
                             "states in both seats. Claude or GPT and deployed Qwen receive "
                             "the exact league-v4 full-match observation and v3 shot system "
                             "prompt, with v8 guarded Pooltool cushion contacts, unchanged "
                             "8-ball rules, and native outcomes."),
                runtime=DockerfileBuild("Dockerfile"),
                tasks=[task(seed, seat, args.deployment_id)
                       for seed in range(RACK_SEEDS) for seat in (0, 1)],
            )
            receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME,
                           build_images=True,
                           idempotency_key=key(f"upload/{args.deployment_id}"))
            entry["bench_id"] = receipt.bench_id
            save(saved)
        bench_id = entry["bench_id"]
        print("Match spec:", bench_id, links.spec(PROJECT_ID, bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Match spec is not ready: {readiness}")
        verify_spec(client, bench_id, args.deployment_id)
        return

    if args.command == "eval":
        verify_diagnostics(client, entry.get("diagnostics", {}))
        bench_id = entry.get("bench_id")
        if not bench_id:
            raise RuntimeError("Upload this deployment's match spec first")
        verify_spec(client, bench_id, args.deployment_id)
        evals = entry.setdefault("evals", {})
        for name, slug in MODELS.items():
            if args.model not in ("all", name):
                continue
            if name not in evals:
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=slug, task_split="test",
                    options=OPTIONS,
                    display_name=f"8-ball guarded v8: {name} vs step-49 Qwen ({GAME_COUNT} games)",
                    idempotency_key=key(f"eval/{name}/{bench_id}"),
                )
                evals[name] = receipt.eval_run_id
                save(saved)
            print(name, "match eval:", evals[name], links.evaluation(evals[name]), flush=True)
        return

    for seat, diagnostic_id in entry.get("diagnostics", {}).items():
        status = client.diagnostics.get_status(diagnostic_id)
        print("Diagnostic seat", seat, diagnostic_id, status.status)
        if status.status in {"completed", "failed", "cancelled"}:
            report = client.diagnostics.get_diagnostics(diagnostic_id)
            for item in report.tasks:
                print(" ", item.status, item.termination_reason, item.reward, item.failure)
    if bench_id := entry.get("bench_id"):
        print("Match spec:", bench_id, links.spec(PROJECT_ID, bench_id))
    for name, run_id in entry.get("evals", {}).items():
        if args.model not in ("all", name):
            continue
        run = client.evals.runs.retrieve(run_id)
        progress = client.evals.runs.progress(run_id)
        live = progress.live
        print(name, run_id, run.status,
              "scored", live.scored_rollouts if live else None,
              "failed", live.failed_rollouts if live else None,
              "remaining", progress.remaining_rollouts, links.evaluation(run_id))
        if args.command == "report":
            print(json.dumps(report_eval(client, entry["bench_id"], args.deployment_id,
                                         run_id, name), indent=2))


if __name__ == "__main__":
    main()
