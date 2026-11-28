"""Upload and evaluate the frozen, playable-aligned post-break match spec."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "match_cloud_v5"
STATE = ROOT / ".trajectory-match-v5-state.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
ORG_KEY = "sf-hackathon"
# Keep the name and task labels compatible with match_cloud_v4_compare.py.
SPEC_NAME = "eight-ball-v4-post-break-match-vs-trained-qwen"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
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
    ".dockerignore", "Dockerfile", "harness.py", "snapshots.py", "snapshots.jsonl",
    "physics_v2/engine.py", "physics_v2/generate.py", "physics_v2/tasks.jsonl",
    "physics_v3/__init__.py", "physics_v3/planner.py", "physics_v3/prompt.py",
    "physics_v3/schema.py", "play/server.py",
)
# Hash of the named file hashes, sorted as compact JSON. This fixes the runtime
# bytes across uploads for both Qwen deployments.
FROZEN_SHA256 = "a38a2368986b6904090ce3f90b288e2bebb6f4c65ebc8e581c9c16a5c3c6fbf5"


def prepare_runtime() -> str:
    """Verify the fixed package, opening states, and playable source copies."""
    actual = {path.relative_to(RUNTIME).as_posix() for path in RUNTIME.rglob("*")
              if path.is_file() and path.name != "README.md"
              and path.name != ".DS_Store" and path.suffix != ".pyc"}
    if actual != set(PACKAGE_FILES):
        raise RuntimeError(f"Unexpected or missing runtime files: {sorted(actual ^ set(PACKAGE_FILES))}")
    hashes = {name: hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest()
              for name in PACKAGE_FILES}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()
    if digest != FROZEN_SHA256:
        raise RuntimeError(f"Frozen runtime changed: {digest} != {FROZEN_SHA256}")
    for name in ("physics_v3/prompt.py", "play/server.py"):
        if (RUNTIME / name).read_bytes() != (ROOT / name).read_bytes():
            raise RuntimeError(f"Playable source changed since freezing: {name}")
    from match_cloud_v5.snapshots import verify_snapshots
    verify_snapshots()
    return digest


def task(seed: int, actor_seat: int, deployment_id: str,
         *, with_runtime: bool = False) -> TaskSpec:
    data = dict(
        name=f"v4-post-break-seed-{seed:02d}-seat-{actor_seat}",
        split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={"POOL_MATCH_ORG_KEY": SecretRef(secret_ref=SECRET_NAME),
                  "POOL_BOT_DEPLOYMENT_ID": deployment_id},
        tags=["8-ball", "post-break-match", "v3-controls", "trained-qwen-opponent"],
    )
    if with_runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def key(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG_KEY}/{SPEC_NAME}/playable/{value}"))


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(saved: dict) -> None:
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    temporary.replace(STATE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "diagnose", "upload", "eval", "status"))
    parser.add_argument("--deployment-id", help="Fixed deployed Qwen opponent")
    parser.add_argument("--model", choices=("all", *MODELS), default="all",
                        help="Model to evaluate; default: both")
    args = parser.parse_args()
    if args.command == "check":
        print("Frozen runtime SHA-256:", prepare_runtime())
        return
    if not args.deployment_id:
        parser.error("--deployment-id is required")
    digest = prepare_runtime()
    saved = state()
    if saved and saved.get("runtime_sha256") != digest:
        raise RuntimeError("State belongs to a different runtime")
    saved.setdefault("runtime_sha256", digest)
    entry = saved.setdefault("deployments", {}).setdefault(args.deployment_id, {})

    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {organization}")
    links = PlatformLinks.from_client(client)

    if args.command == "diagnose":
        diagnostics = entry.setdefault("diagnostics", {})
        for seat in (0, 1):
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
        if not entry.get("bench_id"):
            spec = BenchmarkSpec(
                name=SPEC_NAME,
                description=("Balanced post-break 8-ball matches from 50 frozen legal-break "
                             "states in both seats, using the current playable v3 prompt, "
                             "physics, rules, and cue-placement fallback against fixed Qwen."),
                runtime=DockerfileBuild("Dockerfile"),
                tasks=[task(seed, seat, args.deployment_id)
                       for seed in range(RACK_SEEDS) for seat in (0, 1)],
            )
            receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME,
                           build_images=True,
                           idempotency_key=key(f"upload/{args.deployment_id}/{digest}"))
            entry["bench_id"] = receipt.bench_id
            save(saved)
        bench_id = entry["bench_id"]
        print("Match spec:", bench_id, links.spec(PROJECT_ID, bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Match spec is not ready: {readiness}")
        return

    if args.command == "eval":
        bench_id = entry.get("bench_id")
        if not bench_id:
            raise RuntimeError("Upload this deployment's match spec first")
        evals = entry.setdefault("evals", {})
        for name, slug in MODELS.items():
            if args.model not in ("all", name):
                continue
            if name not in evals:
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=slug, task_split="test",
                    options=OPTIONS,
                    display_name=f"8-ball playable post-break: {name} vs trained Qwen ({GAME_COUNT} games)",
                    idempotency_key=key(f"eval/{name}/{bench_id}"),
                )
                evals[name] = receipt.eval_run_id
                save(saved)
            print(name, "match eval:", evals[name], links.evaluation(evals[name]), flush=True)
        return

    for seat, diagnostic_id in entry.get("diagnostics", {}).items():
        diagnostic = client.diagnostics.get_status(diagnostic_id)
        print("Diagnostic seat", seat, diagnostic_id, diagnostic.status)
    if bench_id := entry.get("bench_id"):
        print("Match spec:", bench_id, links.spec(PROJECT_ID, bench_id))
    for name, run_id in entry.get("evals", {}).items():
        run = client.evals.runs.retrieve(run_id)
        progress = client.evals.runs.progress(run_id)
        live = progress.live
        print(name, run_id, run.status,
              "scored", live.scored_rollouts if live else None,
              "failed", live.failed_rollouts if live else None,
              "remaining", progress.remaining_rollouts, links.evaluation(run_id))


if __name__ == "__main__":
    main()
