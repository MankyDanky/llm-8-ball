"""Idempotent Trajectory launcher and native audit for paired varied-break matches.

The spec pins the currently playable step-49 Qwen deployment. Each Claude or
GPT evaluation plays the same 50 fresh legal break racks in both actor seats.
`check` is local; no cloud work is started until `diagnose`, `upload`, or `eval`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from match_cloud_break_v11.openings import (RACKS, SEED_BASE,
                                             audit_prior_openings,
                                             verify_openings)
from match_cloud_break_v11.report import summarize_matches
from match_cloud_v8_run import PACKAGE_FILES as V8_PACKAGE_FILES
from match_cloud_v8_run import RUNTIME as V8_RUNTIME
from match_cloud_v8_run import prepare_runtime as verify_v8_runtime


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "match_cloud_break_v11"
STATE = ROOT / ".trajectory-match-break-v11-state.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
ORG_KEY = "sf-hackathon"
SPEC_NAME = "eight-ball-v11-guarded-varied-break-vs-step49-qwen"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
QWEN_MODEL = "Qwen/Qwen3.6-35B-A3B"
MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
GAME_COUNT = RACKS * 2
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
PACKAGE_FILES = tuple(sorted((set(V8_PACKAGE_FILES) -
                              {"snapshots.py", "snapshots.jsonl"}) |
                             {"__init__.py", "openings.py", "openings.jsonl",
                              "play/rack.py", "report.py"}))
# Hash of sorted per-file SHA-256 values, pinning the exact cloud runtime bytes.
FROZEN_SHA256 = "7fbf94a50ec76e13eff2b8b188bcff12797fadedb94339e05da8f44a26889c33"
TASK_LABEL = re.compile(r"v11-break-seed-(\d{10})-seat-([01])")


def runtime_digest() -> str:
    hashes = {name: hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest()
              for name in PACKAGE_FILES}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def prepare_runtime() -> str:
    verify_v8_runtime()
    actual = {path.relative_to(RUNTIME).as_posix() for path in RUNTIME.rglob("*")
              if path.is_file() and path.name not in {"README.md", ".DS_Store"}
              and path.suffix != ".pyc"}
    if actual != set(PACKAGE_FILES):
        raise RuntimeError(f"Unexpected or missing runtime files: {sorted(actual ^ set(PACKAGE_FILES))}")
    for name in V8_PACKAGE_FILES:
        if name in {"harness.py", "snapshots.py", "snapshots.jsonl"}:
            continue
        if (RUNTIME / name).read_bytes() != (V8_RUNTIME / name).read_bytes():
            raise RuntimeError(f"Guarded v8 gameplay changed in the break benchmark: {name}")
    if (RUNTIME / "play/rack.py").read_bytes() != (ROOT / "play/rack.py").read_bytes():
        raise RuntimeError("The packaged rack generator differs from playable make_varied_break")
    verify_openings()
    audit_prior_openings()
    digest = runtime_digest()
    if digest != FROZEN_SHA256:
        raise RuntimeError(f"Break benchmark runtime changed: {digest} != {FROZEN_SHA256}")
    return digest


def task(seed: int, actor_seat: int, *, with_runtime: bool = False) -> TaskSpec:
    if type(seed) is not int or not SEED_BASE <= seed < SEED_BASE + RACKS:
        raise ValueError("Seed is outside the 50 frozen break racks")
    if actor_seat not in (0, 1) or isinstance(actor_seat, bool):
        raise ValueError("Actor seat must be 0 or 1")
    args = dict(
        name=f"v11-break-seed-{seed}-seat-{actor_seat}", split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  "POOL_BOT_DEPLOYMENT_ID": DEPLOYMENT_ID},
        tags=["8-ball", "varied-break-match", "league-v4-observation",
              "v3-full-shot-controls", "guarded-cushion-v8", "step49-qwen"],
    )
    if with_runtime:
        args["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**args)


def key(value: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG_KEY}/{SPEC_NAME}/{FROZEN_SHA256}/{DEPLOYMENT_ID}/{value}"))


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def write_state(data: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def require_organization(client: Client) -> None:
    org = client.organizations.retrieve_current()
    if org["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {org}")


def verify_deployment(client: Client) -> object:
    deployment = client.deployments.retrieve(DEPLOYMENT_ID)
    if (deployment.deployment_id != DEPLOYMENT_ID or
            deployment.agent_id != PROJECT_ID or
            deployment.checkpoint_id != CHECKPOINT_ID or
            deployment.base_model_slug != QWEN_MODEL or
            deployment.role != "test" or deployment.status != "DEPLOYED" or
            not deployment.test_model_slug):
        raise ValueError("Direct-match opponent is not the playable step-49 checkpoint")
    return deployment


def verify_diagnostics(client: Client, diagnostics: dict) -> None:
    if set(diagnostics) != {"0", "1"}:
        raise RuntimeError("Both actor-seat diagnostics are required before upload or eval")
    opening = verify_openings()[SEED_BASE]
    for seat in ("0", "1"):
        diagnostic_id = diagnostics[seat].get("id")
        if not diagnostic_id or client.diagnostics.get_status(diagnostic_id).status != "completed":
            raise RuntimeError(f"Diagnostic seat {seat} is incomplete")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if (report.failure or report.base_model_slug != MODELS["claude"] or
                len(report.tasks or []) != 1):
            raise RuntimeError(f"Diagnostic seat {seat} lacks one clean game")
        result = report.tasks[0]
        if (result.status != "completed" or result.termination_reason != "ENV_DONE" or
                result.reward not in (0.0, 0.5, 1.0) or result.failure or
                not result.trajectory_id):
            raise RuntimeError(f"Diagnostic seat {seat} failed native grading: {result}")
        trajectory = client.trajectories.retrieve(result.trajectory_id,
                                                  include_reward_components=True)
        components = [part for part in trajectory.reward_components or []
                      if part.name == "match_result"]
        if (trajectory.status != "completed" or
                trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != result.task_id or
                trajectory.reward != result.reward or len(components) != 1 or
                components[0].value != result.reward or
                not components[0].explanation):
            raise RuntimeError(f"Diagnostic seat {seat} lacks a native match result")
        try:
            summary = json.loads(components[0].explanation)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Diagnostic seat {seat} has a malformed summary") from exc
        shots = summary.get("shots")
        first_shot_valid = (
            type(shots) is int and 0 <= shots <= 80 and
            (summary.get("first_shot_phase") == "break" and
             summary.get("break_shooter") == 0 if shots else
             summary.get("first_shot_phase") is None and
             summary.get("break_shooter") is None and
             summary.get("ending", "").startswith("invalid_"))
        )
        if (summary.get("seed") != SEED_BASE or summary.get("actor_seat") != int(seat) or
                summary.get("opening") != opening["opening"] or
                summary.get("rack_sha256") != opening["state_sha256"] or
                summary.get("rack_geometry_sha256") != opening["geometry_sha256"] or
                summary.get("first_attempt_phase") != "break" or
                not first_shot_valid):
            raise RuntimeError(f"Diagnostic seat {seat} did not start from the frozen break")


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple[int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"Wrong direct-match spec: {spec.name}")
    if list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise ValueError("Direct-match spec unexpectedly has training tasks")
    expected = {(seed, seat) for seed in range(SEED_BASE, SEED_BASE + RACKS)
                for seat in (0, 1)}
    mapping: dict[str, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    runtime_ids: set[str] = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        match = TASK_LABEL.fullmatch(item.label or "")
        if match is None:
            raise ValueError(f"Unexpected task label: {item.label}")
        identity = int(match[1]), int(match[2])
        if (identity not in expected or identity in seen or not item.task_id or
                item.task_id in mapping or item.split != "test" or
                not item.runtime_id or item.run_command !=
                f"python -u /app/harness.py --seed {identity[0]} --actor-seat {identity[1]}" or
                not item.env_vars or
                item.env_vars.get("POOL_BOT_DEPLOYMENT_ID") != DEPLOYMENT_ID or
                getattr(item.env_vars.get(SECRET_NAME), "secret_ref", None) != SECRET_NAME):
            raise ValueError(f"Wrong game identity or deployment: {item.label}")
        seen.add(identity)
        mapping[item.task_id] = identity
        runtime_ids.add(item.runtime_id)
    if seen != expected or len(tasks) != GAME_COUNT or len(runtime_ids) != 1:
        raise ValueError("Spec lacks exactly 100 paired games on one runtime")
    runtime_id = next(iter(runtime_ids))
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise ValueError("Spec lacks a verifiable runtime content hash")
    return mapping, runtime[0].content_hash


def report_eval(client: Client, bench_id: str, run_id: str, model: str) -> dict:
    if model not in MODELS:
        raise ValueError(f"Unknown direct-match model: {model}")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODELS[model] or
            run.deployment_id is not None or
            run.parent_checkpoint_id is not None or run.training_run_id is not None or
            selection is None or selection.split != "test" or
            selection.available_task_count != GAME_COUNT or
            selection.selected_task_count != GAME_COUNT or
            run.total_rollouts != GAME_COUNT):
        raise ValueError(f"Evaluation {run_id} is not the complete expected match")
    if (run.options is None or
            {name: getattr(run.options, name, None) for name in OPTIONS} != OPTIONS):
        raise ValueError(f"Evaluation {run_id} changed inference options")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or
            progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != GAME_COUNT or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise ValueError(f"Evaluation {run_id} lacks 100 clean native game grades")
    task_ids, runtime_hash = verify_spec(client, bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if len(rewards) != GAME_COUNT:
        raise ValueError(f"Evaluation {run_id} has {len(rewards)} native rewards")
    seen_tasks: set[str] = set()
    seen_trajectories: set[str] = set()
    rows: list[tuple[float, dict]] = []
    for item in rewards:
        if (item.task_id not in task_ids or item.task_id in seen_tasks or
                not item.trajectory_id or item.trajectory_id in seen_trajectories or
                type(item.reward) not in (int, float) or
                not math.isfinite(item.reward) or item.reward not in (0.0, 0.5, 1.0)):
            raise ValueError(f"Unexpected or repeated native reward in {run_id}")
        seen_tasks.add(item.task_id)
        seen_trajectories.add(item.trajectory_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        if (trajectory.status != "completed" or
                trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != item.task_id or trajectory.reward != item.reward):
            raise ValueError(f"Trajectory {item.trajectory_id} has no native game outcome")
        components = [part for part in trajectory.reward_components or []
                      if part.name == "match_result"]
        if (len(components) != 1 or not components[0].explanation or
                components[0].value != item.reward):
            raise ValueError(f"Trajectory {item.trajectory_id} lacks matching native grade")
        try:
            summary = json.loads(components[0].explanation)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Trajectory {item.trajectory_id} has malformed summary") from exc
        if (not isinstance(summary, dict) or
                (summary.get("seed"), summary.get("actor_seat")) != task_ids[item.task_id]):
            raise ValueError(f"Trajectory {item.trajectory_id} differs from its task identity")
        rows.append((item.reward, summary))
    details = summarize_matches(rows)
    if (run.reward_mean is None or not math.isfinite(run.reward_mean) or
            abs(run.reward_mean - details["actor_match_score"]) > 0.0001):
        raise ValueError(f"Evaluation {run_id} mean disagrees with game grades")
    if (live.final_reward_mean is not None and
            abs(live.final_reward_mean - run.reward_mean) > 0.0001):
        raise ValueError(f"Evaluation {run_id} progress mean disagrees with native mean")
    interval = details["paired_rack_bootstrap_95_percent_interval"]
    return {
        "eval_id": run_id, "bench_id": bench_id,
        "runtime_content_hash": runtime_hash, "runtime_sha256": FROZEN_SHA256,
        "qwen_checkpoint_id": CHECKPOINT_ID, "qwen_deployment_id": DEPLOYMENT_ID,
        "opponent_model": MODELS[model], "games": GAME_COUNT,
        "qwen_wins": details["qwen_wins"], "opponent_wins": details["actor_wins"],
        "draws": details["draws"],
        "qwen_match_score": round(1 - details["actor_match_score"], 4),
        "qwen_paired_rack_bootstrap_95_percent_interval":
            [round(1 - interval[1], 4), round(1 - interval[0], 4)],
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "diagnose", "upload", "eval",
                                            "status", "report"))
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--seat", type=int, choices=(0, 1),
                        help="For diagnostics, run one seat; default both")
    args = parser.parse_args()
    digest = prepare_runtime()
    if args.command == "check":
        print(json.dumps({"spec": SPEC_NAME, "runtime_sha256": digest,
                          "racks": RACKS, "games_per_model": GAME_COUNT,
                          "seed_range": [SEED_BASE, SEED_BASE + RACKS - 1],
                          "models": MODELS, "options": OPTIONS}, indent=2))
        return
    saved = read_state()
    if saved and saved.get("runtime_sha256") != digest:
        raise RuntimeError("Saved direct-match state belongs to a different runtime")
    saved.setdefault("runtime_sha256", digest)
    saved.setdefault("deployment_id", DEPLOYMENT_ID)
    if saved["deployment_id"] != DEPLOYMENT_ID:
        raise RuntimeError("Saved direct-match state belongs to another deployment")
    client = Client()
    require_organization(client)
    verify_deployment(client)
    links = PlatformLinks.from_client(client)

    if args.command == "diagnose":
        diagnostics = saved.setdefault("diagnostics", {})
        for seat in ((args.seat,) if args.seat is not None else (0, 1)):
            record = diagnostics.setdefault(str(seat), {})
            if not record.get("id"):
                if record.get("submitted"):
                    raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retrying")
                record["submitted"] = True
                write_state(saved)
                receipt = start_task_diagnostic(
                    client, task(SEED_BASE, seat, with_runtime=True),
                    agent_id=PROJECT_ID, root=RUNTIME, base_model_slug=MODELS["claude"],
                    options={name: value for name, value in OPTIONS.items()
                             if not name.startswith("val_")},
                )
                record["id"] = receipt.benchmark_diagnostic_id
                write_state(saved)
            print("Diagnostic seat", seat, record["id"], flush=True)
        return

    if args.command == "upload":
        verify_diagnostics(client, saved.get("diagnostics", {}))
        if not saved.get("bench_id"):
            spec = BenchmarkSpec(
                name=SPEC_NAME,
                description=("100 paired full-game 8-ball matches from 50 physically varied "
                             "legal break racks in both actor seats. Claude or GPT and deployed "
                             "step-49 Qwen receive identical league-v4 observations and v3 "
                             "full-shot controls. Gameplay uses the frozen v8 guarded Pooltool "
                             "transitions and native match-result grading."),
                runtime=DockerfileBuild("Dockerfile"),
                tasks=[task(seed, seat) for seed in range(SEED_BASE, SEED_BASE + RACKS)
                       for seat in (0, 1)],
            )
            receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME,
                           build_images=True, idempotency_key=key("upload"))
            saved["bench_id"] = receipt.bench_id
            write_state(saved)
        bench_id = saved["bench_id"]
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Direct-match spec {bench_id} is not ready")
        verify_spec(client, bench_id)
        print("Direct-match spec:", bench_id, links.spec(PROJECT_ID, bench_id), flush=True)
        return

    if args.command == "eval":
        verify_diagnostics(client, saved.get("diagnostics", {}))
        bench_id = saved.get("bench_id")
        if not bench_id:
            raise RuntimeError("Upload the direct-match spec first")
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Direct-match spec {bench_id} is not ready")
        verify_spec(client, bench_id)
        evals = saved.setdefault("evals", {})
        for name, slug in MODELS.items():
            if args.model not in ("all", name):
                continue
            if name not in evals:
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=slug, task_split="test",
                    options=OPTIONS,
                    display_name=f"8-ball varied-break: {name} vs step-49 Qwen ({GAME_COUNT} games)",
                    idempotency_key=key(f"eval/{name}/{bench_id}"),
                )
                evals[name] = receipt.eval_run_id
                write_state(saved)
            print(name, "match eval:", evals[name], links.evaluation(evals[name]), flush=True)
        return

    for seat, record in saved.get("diagnostics", {}).items():
        if record.get("id"):
            status = client.diagnostics.get_status(record["id"])
            print("Diagnostic seat", seat, record["id"], status.status)
        elif record.get("submitted"):
            print("Diagnostic seat", seat, "submission receipt missing")
    if bench_id := saved.get("bench_id"):
        print("Direct-match spec:", bench_id, links.spec(PROJECT_ID, bench_id))
    if args.command == "report":
        required = set(MODELS) if args.model == "all" else {args.model}
        if missing := required - set(saved.get("evals", {})):
            raise RuntimeError(f"Missing direct-match evaluations: {sorted(missing)}")
    for name, run_id in saved.get("evals", {}).items():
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
            print(json.dumps(report_eval(client, saved["bench_id"], run_id, name),
                             indent=2))


if __name__ == "__main__":
    main()
