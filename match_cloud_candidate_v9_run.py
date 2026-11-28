"""Versioned guarded direct matches for the final gate's selected Qwen candidate.

This runner reuses the byte-frozen v8 game runtime and its 50 post-break racks.
The only task input that changes is POOL_BOT_DEPLOYMENT_ID. No command trains,
creates a deployment, changes the playable bot, or edits the v8 benchmark.

The final gate must have completed and natively audited both paired runs before
the selected checkpoint can enter this direct Claude/GPT comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from final_gate_v10.report import (BASELINE_CHECKPOINT_ID, MODEL, PROJECT_ID,
                                   compare_runs, read_run)
from final_gate_v10_run import (evaluation_request, project_id, read_state as final_state,
                                request_key as final_request_key, verified_checkpoint)
from match_cloud_v4_run import summarize_matches
from match_cloud_v8_run import (DEPLOYMENT_ID as V8_DEPLOYMENT_ID, FROZEN_SHA256,
                                GAME_COUNT, MODELS, OPTIONS, ORG_KEY, RACK_SEEDS,
                                RUNTIME, SECRET_NAME, prepare_runtime,
                                verify_spec as verify_v8_spec)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-match-candidate-v9-state.json"
SPEC_VERSION = "v9"
SPEC_NAME = "eight-ball-v9-guarded-league-prompt-post-break-vs-selected-qwen"
TASK_LABEL = re.compile(r"v9-guarded-candidate-seed-(\d{2})-seat-([01])")
ID_PATTERN = re.compile(r"dpy_[A-Za-z0-9]+")
V8_REFERENCE_BENCH_ID = "bm_d7488e2fe854411ea2e41b34d2946abc"


@dataclass(frozen=True)
class Selection:
    training_id: str
    checkpoint_id: str
    deployment_id: str
    final_bench_id: str
    final_runtime_digest: str

    def identity(self) -> dict[str, str]:
        return {
            "training_id": self.training_id,
            "checkpoint_id": self.checkpoint_id,
            "deployment_id": self.deployment_id,
            "final_bench_id": self.final_bench_id,
            "final_runtime_digest": self.final_runtime_digest,
            "project_id": PROJECT_ID,
            "base_model_slug": MODEL,
            "spec_version": SPEC_VERSION,
            "runtime_sha256": FROZEN_SHA256,
        }


def selected_candidate(deployment_id: str, *, training_id: str | None = None,
                       checkpoint_id: str | None = None, data: dict | None = None) -> Selection:
    """Bind a deployment to the one candidate frozen before the final holdout."""
    if not ID_PATTERN.fullmatch(deployment_id):
        raise ValueError("Provide a valid candidate deployment ID")
    data = final_state() if data is None else data
    frozen = data.get("selection")
    if not isinstance(frozen, dict) or any(not frozen.get(name) for name in
                                            ("training_id", "checkpoint_id", "bench_id",
                                             "runtime_digest")):
        raise RuntimeError("The final gate has no preselected candidate yet")
    if training_id is not None and training_id != frozen["training_id"]:
        raise ValueError("Training run differs from the final gate's selected candidate")
    if checkpoint_id is not None and checkpoint_id != frozen["checkpoint_id"]:
        raise ValueError("Checkpoint differs from the final gate's selected candidate")
    if frozen["checkpoint_id"] == BASELINE_CHECKPOINT_ID:
        raise ValueError("The final gate selected the playable baseline checkpoint")
    return Selection(frozen["training_id"], frozen["checkpoint_id"], deployment_id,
                     frozen["bench_id"], frozen["runtime_digest"])


def require_final_gate(client: Client, selected: Selection, *, data: dict | None = None) -> dict:
    """Audit the complete final baseline and selected-candidate evaluations."""
    data = final_state() if data is None else data
    if selected != selected_candidate(selected.deployment_id, data=data):
        raise RuntimeError("Candidate selection changed after the match was configured")
    operations = data.get("operations", {})
    run_ids: dict[str, str] = {}
    for role, checkpoint_id in (("baseline", BASELINE_CHECKPOINT_ID),
                                ("candidate", selected.checkpoint_id)):
        request = evaluation_request(
            role=role, bench_id=selected.final_bench_id, project=PROJECT_ID,
            checkpoint_id=checkpoint_id,
            selected_checkpoint_id=selected.checkpoint_id,
        )
        record = operations.get(final_request_key(request), {})
        run_id = record.get("run_id")
        if not run_id or record.get("request") != request:
            raise RuntimeError(f"The final gate has no recorded {role} evaluation")
        run_ids[role] = run_id
    baseline = read_run(client, run_ids["baseline"])
    candidate = read_run(client, run_ids["candidate"])
    if (baseline.bench_id != selected.final_bench_id or
            candidate.bench_id != selected.final_bench_id or
            candidate.checkpoint_id != selected.checkpoint_id):
        raise RuntimeError("The native final runs differ from the selected candidate")
    compare_runs(baseline, candidate)
    return run_ids


def verify_deployment(client: Client, selected: Selection) -> object:
    """Resolve checkpoint lineage and the existing test deployment, read only."""
    if project_id(client) != PROJECT_ID:
        raise RuntimeError("The selected project differs from the match project")
    checkpoint = verified_checkpoint(
        client, project=PROJECT_ID, training_id=selected.training_id,
        checkpoint_id=selected.checkpoint_id,
    )
    exact = client.rl.checkpoints.retrieve(selected.training_id,
                                           step_index=checkpoint.step_index)
    if (exact.checkpoint_id != selected.checkpoint_id or
            exact.training_run_id != selected.training_id or
            exact.base_model_slug != MODEL or not exact.is_deployable):
        raise ValueError("Committed candidate checkpoint changed at its training step")
    deployment = client.deployments.retrieve(selected.deployment_id)
    if (deployment.deployment_id != selected.deployment_id or
            deployment.agent_id != PROJECT_ID or
            deployment.checkpoint_id != selected.checkpoint_id or
            deployment.checkpoint_step != checkpoint.step_index or
            deployment.base_model_slug != MODEL or
            deployment.role != "test" or deployment.status != "DEPLOYED" or
            not deployment.test_model_slug):
        raise ValueError("Deployment does not serve the selected Qwen checkpoint in the project")
    return deployment


def task(seed: int, actor_seat: int, deployment_id: str,
         *, with_runtime: bool = False) -> TaskSpec:
    if not 0 <= seed < RACK_SEEDS or actor_seat not in (0, 1):
        raise ValueError("Expected one frozen rack seed and actor seat 0 or 1")
    if not ID_PATTERN.fullmatch(deployment_id):
        raise ValueError("Invalid candidate deployment ID")
    args = dict(
        name=f"v9-guarded-candidate-seed-{seed:02d}-seat-{actor_seat}",
        split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={SECRET_NAME: SecretRef(secret_ref=SECRET_NAME),
                  "POOL_BOT_DEPLOYMENT_ID": deployment_id},
        tags=["8-ball", "post-break-match", "league-v4-observation",
              "guarded-cushion-v8", "selected-candidate-qwen", SPEC_VERSION],
    )
    if with_runtime:
        args["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**args)


def build_spec(deployment_id: str) -> BenchmarkSpec:
    prepare_runtime()
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=(
            "Version 9 selected-candidate direct match: 100 games from the exact 50 "
            "frozen v8 post-break racks in both actor seats. The byte-frozen v8 runtime "
            "preserves league-v4 observation, v3 shot prompt, guarded Pooltool physics, "
            "8-ball rules, parser and native match_result grading. Only the existing "
            "selected Qwen deployment ID changes."
        ),
        runtime=DockerfileBuild("Dockerfile"),
        tasks=[task(seed, seat, deployment_id)
               for seed in range(RACK_SEEDS) for seat in (0, 1)],
    )


def request_key(selected: Selection, kind: str) -> str:
    payload = {**selected.identity(), "spec_name": SPEC_NAME, "kind": kind}
    packed = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, f"{ORG_KEY}/{packed}"))


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"deployments": {}}


def write_state(data: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def entry_for(selected: Selection) -> dict:
    """Reserve candidate identity before any cloud submission."""
    data = read_state()
    entries = data.setdefault("deployments", {})
    identity = selected.identity()
    entry = entries.get(selected.deployment_id)
    if entry is None:
        entry = {"identity": identity, "diagnostics": {}, "evals": {}}
        entries[selected.deployment_id] = entry
        write_state(data)
    elif entry.get("identity") != identity:
        raise RuntimeError("Saved match state belongs to a different selected checkpoint")
    return entry


def update_entry(selected: Selection, entry: dict) -> None:
    data = read_state()
    previous = data.setdefault("deployments", {}).get(selected.deployment_id)
    if previous is None or previous.get("identity") != selected.identity():
        raise RuntimeError("Saved match selection changed while updating state")
    data["deployments"][selected.deployment_id] = entry
    write_state(data)


def require_organization(client: Client) -> None:
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}")


def verify_diagnostics(client: Client, diagnostics: dict) -> None:
    if set(diagnostics) != {"0", "1"}:
        raise RuntimeError("Both actor-seat diagnostics are required before upload or eval")
    for seat in ("0", "1"):
        diagnostic_id = diagnostics[seat].get("id")
        if not diagnostic_id or client.diagnostics.get_status(diagnostic_id).status != "completed":
            raise RuntimeError(f"Diagnostic seat {seat} is incomplete")
        report = client.diagnostics.get_diagnostics(diagnostic_id)
        if report.failure or len(report.tasks or []) != 1:
            raise RuntimeError(f"Diagnostic seat {seat} lacks one clean game")
        result = report.tasks[0]
        if (result.status != "completed" or result.termination_reason != "ENV_DONE" or
                result.reward not in {0.0, 0.5, 1.0} or result.failure):
            raise RuntimeError(f"Diagnostic seat {seat} failed native grade: {result}")


def verify_spec(client: Client, bench_id: str, deployment_id: str) -> tuple[dict[str, tuple[int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME:
        raise ValueError(f"Wrong versioned candidate match spec: {spec.name}")
    if list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise ValueError("Candidate direct match spec unexpectedly has training tasks")
    expected = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
    mapping: dict[str, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    runtime_ids: set[str] = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        match = TASK_LABEL.fullmatch(item.label or "")
        if match is None:
            raise ValueError(f"Unexpected task label: {item.label}")
        identity = int(match[1]), int(match[2])
        if (identity not in expected or identity in seen or
                not item.task_id or item.task_id in mapping or
                item.split != "test" or not item.runtime_id or
                item.run_command !=
                f"python -u /app/harness.py --seed {identity[0]} --actor-seat {identity[1]}" or
                not item.env_vars or
                item.env_vars.get("POOL_BOT_DEPLOYMENT_ID") != deployment_id or
                getattr(item.env_vars.get(SECRET_NAME), "secret_ref", None) != SECRET_NAME):
            raise ValueError(f"Wrong game identity, runtime, or deployment: {item.label}")
        seen.add(identity)
        mapping[item.task_id] = identity
        runtime_ids.add(item.runtime_id)
    if seen != expected or len(tasks) != GAME_COUNT or len(runtime_ids) != 1:
        raise ValueError("Spec lacks exactly 100 paired games on one runtime")
    runtime_id = next(iter(runtime_ids))
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise ValueError("Spec has no verifiable runtime content hash")
    reference_hash = verify_v8_spec(client, V8_REFERENCE_BENCH_ID, V8_DEPLOYMENT_ID)
    if runtime[0].content_hash != reference_hash:
        raise ValueError("Candidate runtime differs from the original guarded v8 runtime")
    return mapping, runtime[0].content_hash


def report_eval(client: Client, selected: Selection, bench_id: str,
                run_id: str, model: str) -> dict:
    """Reject anything short of 100 distinct native ENV_DONE game grades."""
    if model not in MODELS:
        raise ValueError(f"Unknown direct-match actor model: {model}")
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
        raise ValueError(f"Evaluation {run_id} is not the complete expected direct match")
    if run.options is None or {name: getattr(run.options, name, None)
                               for name in OPTIONS} != OPTIONS:
        raise ValueError(f"Evaluation {run_id} changed inference options")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or
            progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != GAME_COUNT or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or
            live.running_rollouts != 0 or live.waiting_rollouts != 0 or
            live.awaiting_result_rollouts != 0):
        raise ValueError(f"Evaluation {run_id} lacks 100 cleanly scored games")
    task_ids, runtime_hash = verify_spec(client, bench_id, selected.deployment_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if len(rewards) != GAME_COUNT:
        raise ValueError(f"Evaluation {run_id} has {len(rewards)} native rewards")
    seen_tasks: set[str] = set()
    seen_trajectories: set[str] = set()
    rows = []
    for item in rewards:
        if (item.task_id not in task_ids or item.task_id in seen_tasks or
                not item.trajectory_id or item.trajectory_id in seen_trajectories or
                type(item.reward) not in (int, float) or
                not math.isfinite(item.reward) or item.reward not in {0.0, 0.5, 1.0}):
            raise ValueError(f"Unexpected, repeated, or invalid native reward in {run_id}")
        seen_tasks.add(item.task_id)
        seen_trajectories.add(item.trajectory_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        if (trajectory.status != "completed" or
                trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != item.task_id or
                trajectory.reward != item.reward):
            raise ValueError(f"Trajectory {item.trajectory_id} has an invalid native outcome")
        components = [part for part in trajectory.reward_components or []
                      if part.name == "match_result"]
        if (len(components) != 1 or not components[0].explanation or
                components[0].value != item.reward):
            raise ValueError(f"Trajectory {item.trajectory_id} lacks one matching native grade")
        try:
            summary = json.loads(components[0].explanation)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Trajectory {item.trajectory_id} has malformed match summary") from exc
        if (not isinstance(summary, dict) or
                (summary.get("seed"), summary.get("actor_seat")) != task_ids[item.task_id]):
            raise ValueError(f"Trajectory {item.trajectory_id} summary differs from task identity")
        rows.append((item.reward, summary))
    summary = summarize_matches(rows)
    if (run.reward_mean is None or not math.isfinite(run.reward_mean) or
            abs(run.reward_mean - summary["actor_match_score"]) > 0.0001):
        raise ValueError(f"Evaluation {run_id} native mean disagrees with game results")
    if (live.final_reward_mean is not None and
            abs(live.final_reward_mean - run.reward_mean) > 0.0001):
        raise ValueError(f"Evaluation {run_id} progress mean disagrees with native mean")
    interval = summary["rack_bootstrap_95_percent_interval"]
    return {
        "spec_version": SPEC_VERSION, "eval_id": run_id, "bench_id": bench_id,
        "runtime_hash": runtime_hash, "runtime_sha256": FROZEN_SHA256,
        "training_id": selected.training_id, "checkpoint_id": selected.checkpoint_id,
        "deployment_id": selected.deployment_id, "opponent_model": MODELS[model],
        "games": GAME_COUNT, "qwen_wins": summary["qwen_wins"],
        "opponent_wins": summary["actor_wins"], "draws": summary["draws"],
        "qwen_match_score": round(1.0 - summary["actor_match_score"], 4),
        "qwen_rack_bootstrap_95_percent_interval":
            [round(1.0 - interval[1], 4), round(1.0 - interval[0], 4)],
        "details": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "verify", "diagnose", "upload",
                                            "eval", "status", "report"))
    parser.add_argument("--deployment-id", help="Existing test deployment of the selected checkpoint")
    parser.add_argument("--training-id", help="Optional check against the final gate selection")
    parser.add_argument("--checkpoint-id", help="Optional check against the final gate selection")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--seat", type=int, choices=(0, 1))
    args = parser.parse_args()
    digest = prepare_runtime()
    if args.command == "check":
        print(json.dumps({"spec_name": SPEC_NAME, "spec_version": SPEC_VERSION,
                          "runtime_sha256": digest, "games": GAME_COUNT,
                          "models": MODELS, "options": OPTIONS}, indent=2))
        return
    if not args.deployment_id:
        parser.error("All cloud commands require --deployment-id")
    selected = selected_candidate(args.deployment_id, training_id=args.training_id,
                                  checkpoint_id=args.checkpoint_id)
    client = Client()
    require_organization(client)
    verify_deployment(client, selected)
    if args.command != "status":
        require_final_gate(client, selected)
    if args.command == "verify":
        print(json.dumps(selected.identity(), indent=2))
        return
    links = PlatformLinks.from_client(client)
    entry = entry_for(selected)
    if args.command == "diagnose":
        diagnostics = entry.setdefault("diagnostics", {})
        for seat in ((args.seat,) if args.seat is not None else (0, 1)):
            record = diagnostics.setdefault(str(seat), {})
            if not record.get("id"):
                if record.get("submitted"):
                    raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retrying")
                record["submitted"] = True
                update_entry(selected, entry)
                receipt = start_task_diagnostic(
                    client, task(0, seat, selected.deployment_id, with_runtime=True),
                    agent_id=PROJECT_ID, root=RUNTIME, base_model_slug=MODELS["claude"],
                    options={name: value for name, value in OPTIONS.items()
                             if not name.startswith("val_")},
                )
                record["id"] = receipt.benchmark_diagnostic_id
                update_entry(selected, entry)
            print("Diagnostic seat", seat, record["id"], flush=True)
        return
    if args.command == "upload":
        verify_diagnostics(client, entry.get("diagnostics", {}))
        if not entry.get("bench_id"):
            receipt = push(client, build_spec(selected.deployment_id), agent_id=PROJECT_ID,
                           root=RUNTIME, build_images=True,
                           idempotency_key=request_key(selected, "upload"))
            entry["bench_id"] = receipt.bench_id
            update_entry(selected, entry)
        bench_id = entry["bench_id"]
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Candidate direct match spec {bench_id} is not ready")
        verify_spec(client, bench_id, selected.deployment_id)
        print("Candidate match spec:", bench_id, links.spec(PROJECT_ID, bench_id), flush=True)
        return
    if args.command == "eval":
        verify_diagnostics(client, entry.get("diagnostics", {}))
        bench_id = entry.get("bench_id")
        if not bench_id:
            raise RuntimeError("Upload this deployment's candidate match spec first")
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Candidate direct match spec {bench_id} is not ready")
        verify_spec(client, bench_id, selected.deployment_id)
        evals = entry.setdefault("evals", {})
        for name, slug in MODELS.items():
            if args.model not in ("all", name):
                continue
            if name not in evals:
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=slug, task_split="test",
                    options=OPTIONS,
                    display_name=f"8-ball guarded {SPEC_VERSION}: {name} vs selected Qwen ({GAME_COUNT} games)",
                    idempotency_key=request_key(selected, f"eval/{name}/{bench_id}"),
                )
                evals[name] = receipt.eval_run_id
                update_entry(selected, entry)
            print(name, "match eval:", evals[name], links.evaluation(evals[name]), flush=True)
        return
    for seat, record in entry.get("diagnostics", {}).items():
        if record.get("id"):
            status = client.diagnostics.get_status(record["id"])
            print("Diagnostic seat", seat, record["id"], status.status)
        elif record.get("submitted"):
            print("Diagnostic seat", seat, "submission receipt missing")
    if bench_id := entry.get("bench_id"):
        print("Candidate match spec:", bench_id, links.spec(PROJECT_ID, bench_id))
    if args.command == "report":
        required = set(MODELS) if args.model == "all" else {args.model}
        missing = required - set(entry.get("evals", {}))
        if missing:
            raise RuntimeError(f"No saved candidate match evaluation for {sorted(missing)}")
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
            print(json.dumps(report_eval(client, selected, entry["bench_id"],
                                         run_id, name), indent=2))


if __name__ == "__main__":
    main()
