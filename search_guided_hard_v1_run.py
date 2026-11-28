"""Offline plan/budget and read-only native report for hard-state calibration.

This launcher has no upload, evaluation submission, training, or deployment
command. ``report`` reads an already completed Trajectory evaluation only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from trajectory import Client

from decision_v11_run import (MODEL, SOURCE_CHECKPOINT_ID, SOURCE_TRAINING_ID,
                              checked_client, project_id, runtime_digest)
from search_guided_hard_v1.audit import audit_case, summarize
from search_guided_hard_v1.dataset import (STATES, audit_holdouts,
                                           verify_selection)
from search_guided_hard_v1.packaging import stage_runtime
from search_guided_hard_v1.spec import (REPEATS, SPEC_NAME, TASK_COUNT,
                                        build_spec)


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "search_guided_hard_v1_calibration_report.json"
FROZEN_RUNTIME_SHA256 = "c1705cfb35129e75a392e1eba4e499536bec478cbd251fb361eb3f2c9f0b2af8"
FROZEN_MANIFEST_SHA256 = "89c778bf7ebd1c497fec4d689cd318cbac20006271b51d4de7c19cccc8ef77c1"
OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_num_tasks": TASK_COUNT,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 8,
}
CEILING_USD = 1000.0
RESERVE_USD = 325.0
CALIBRATION_ALLOWANCE_USD = 60.0
HISTORICAL_200_GAME_USD = 17.37907528


def manifest_sha256() -> str:
    spec = build_spec()
    data = {
        "name": spec.name, "description": spec.description,
        "runtime": "DockerfileBuild:Dockerfile",
        "tasks": [{"name": task.name, "split": task.split,
                   "command": task.run_command, "tags": task.tags}
                  for task in spec.tasks],
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def local_identity() -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="pool-hard-cal-plan-") as directory:
        digest = runtime_digest(stage_runtime(directory))
    manifest = manifest_sha256()
    if digest != FROZEN_RUNTIME_SHA256 or manifest != FROZEN_MANIFEST_SHA256:
        raise RuntimeError("Hard-state runtime or task manifest differs from frozen review")
    return digest, manifest


def budget_gate(posted_usd: float, pending_usd: float) -> dict:
    """Prospective arithmetic only; no account wallet or provider cap exists."""
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (posted_usd, pending_usd)):
        raise ValueError("Posted and unposted amounts must be finite nonnegative USD")
    historical_threefold = 3 * TASK_COUNT * HISTORICAL_200_GAME_USD / 200
    planned = max(CALIBRATION_ALLOWANCE_USD, historical_threefold)
    total = posted_usd + pending_usd + planned + RESERVE_USD
    result = {
        "posted_organization_usd_supplied": round(posted_usd, 2),
        "other_unposted_or_running_usd_supplied": round(pending_usd, 2),
        "planned_120_games_plus_diagnostics_usd": round(planned, 2),
        "reserve_usd": RESERVE_USD, "reported_starting_credit_usd": CEILING_USD,
        "planning_total_usd": round(total, 2),
        "passes_arithmetic": total <= CEILING_USD,
        "provider_dollar_cap_verified": False,
        "wallet_balance_verified": False,
    }
    if not result["passes_arithmetic"]:
        raise RuntimeError(f"Hard-state calibration budget failed: {json.dumps(result)}")
    return result


def verify_spec(client: Client, project: str, bench_id: str,
                cloud_runtime_hash: str) -> dict[str, tuple[int, int]]:
    spec = client.specs.retrieve(bench_id)
    local = build_spec()
    if (spec.name != SPEC_NAME or spec.description != local.description or
            spec.agent_id != project or
            not client.specs.retrieve_readiness(bench_id).ready):
        raise RuntimeError("Uploaded hard-state spec identity or readiness differs")
    expected = {(task.split, task.name): task for task in local.tasks}
    found: set[tuple[str, str]] = set()
    mapping: dict[str, tuple[int, int]] = {}
    runtime_ids: set[str] = set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        identity = (item.split, item.label or "")
        task = expected.get(identity)
        if (task is None or identity in found or not item.task_id or
                not item.runtime_id or item.build_status != "ready" or
                item.run_command != task.run_command or
                {category.label for category in item.task_categories or []} !=
                set(task.tags) or item.env_vars not in (None, {})):
            raise RuntimeError(f"Uploaded hard-state task differs: {identity}")
        found.add(identity)
        runtime_ids.add(item.runtime_id)
        if item.split == "test":
            if item.task_id in mapping:
                raise RuntimeError("Duplicate remote hard-state task ID")
            state_text, repeat_text = identity[1].rsplit("-s", 1)[-1].split("-r")
            mapping[item.task_id] = (int(state_text), int(repeat_text))
    if (found != set(expected) or len(runtime_ids) != 1 or
            len(mapping) != TASK_COUNT or
            set(mapping.values()) != {(i, r) for i in range(STATES)
                                      for r in range(REPEATS)}):
        raise RuntimeError("Uploaded hard-state manifest lacks exact unique tasks")
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id in runtime_ids]
    if (len(runtime) != 1 or not cloud_runtime_hash or
            runtime[0].content_hash != cloud_runtime_hash):
        raise RuntimeError("Cloud runtime does not match the supplied upload hash")
    return mapping


def report_eval(client: Client, project: str, bench_id: str, eval_id: str,
                cloud_runtime_hash: str) -> dict:
    mapping = verify_spec(client, project, bench_id, cloud_runtime_hash)
    run = client.evals.runs.retrieve(eval_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.training_run_id != SOURCE_TRAINING_ID or
            run.deployment_id is not None or
            run.total_rollouts != TASK_COUNT or selection is None or
            selection.split != "test" or
            selection.available_task_count != TASK_COUNT or
            selection.selected_task_count != TASK_COUNT):
        raise RuntimeError("Hard-state eval differs from exact step49 test selection")
    if run.options is None or \
            {name: getattr(run.options, name, None) for name in OPTIONS} != OPTIONS:
        raise RuntimeError("Hard-state eval differs from pinned temperature-1 options")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    if (progress.total_rollouts != TASK_COUNT or
            progress.terminal_rollouts != TASK_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != TASK_COUNT or
            any(getattr(live, name, None) != 0 for name in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Hard-state eval has failed or unfinished attempts")
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id, limit=100))
    if (len(rewards) != TASK_COUNT or
            {row.task_id for row in rewards} != set(mapping) or
            len({row.task_id for row in rewards}) != TASK_COUNT or
            len({row.trajectory_id for row in rewards}) != TASK_COUNT):
        raise RuntimeError("Hard-state eval lacks one native grade per task")
    metadata = list(client.trajectories.list(eval_run_id=eval_id, limit=100))
    if (len(metadata) != TASK_COUNT or
            {row.trajectory_id for row in metadata} !=
            {row.trajectory_id for row in rewards} or
            any(row.status != "completed" or row.termination_reason != "ENV_DONE"
                for row in metadata)):
        raise RuntimeError("Hard-state eval has missing or extra native trajectories")
    cases = []
    for item in rewards:
        actor = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        state_id, repeat_id = mapping[item.task_id]
        cases.append(audit_case(item, actor, state_id=state_id,
                                repeat_id=repeat_id))
    summary = summarize(cases)
    if (run.reward_mean is None or not math.isfinite(run.reward_mean) or
            abs(run.reward_mean - summary["mean_win_reward"]) > 0.000001):
        raise RuntimeError("Native mean differs from fully replayed winner grades")
    return {
        "version": "search-guided-hard-v1-native-report",
        "eval_id": eval_id, "bench_id": bench_id,
        "source_training_id": SOURCE_TRAINING_ID,
        "checkpoint_id": SOURCE_CHECKPOINT_ID,
        "runtime_sha256": FROZEN_RUNTIME_SHA256,
        "manifest_sha256": FROZEN_MANIFEST_SHA256,
        "cloud_runtime_content_hash": cloud_runtime_hash,
        "selection_sha256": hashlib.sha256(
            (ROOT / "search_guided_hard_v1" / "selection.json").read_bytes()).hexdigest(),
        "inference_options": OPTIONS,
        "holdout_audit": audit_holdouts(),
        "summary": summary,
        "cases": sorted(cases, key=lambda row: (row["state_id"], row["repeat_id"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "report"))
    parser.add_argument("--posted-usd", type=float)
    parser.add_argument("--pending-usd", type=float)
    parser.add_argument("--bench-id")
    parser.add_argument("--eval-id")
    parser.add_argument("--cloud-runtime-hash")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runtime_sha, manifest_sha = local_identity()
    if args.command == "plan":
        print(json.dumps({
            "spec": SPEC_NAME, "runtime_sha256": runtime_sha,
            "manifest_sha256": manifest_sha,
            "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
            "source_split": "train", "states": STATES,
            "eval_tasks": TASK_COUNT, "repeats_per_state": REPEATS,
            "selection": [dict(row) for row in verify_selection()],
            "holdout_audit": audit_holdouts(),
            "inference_options": OPTIONS,
            "no_cloud_resource_created": True,
        }, indent=2))
        return
    if args.command == "budget":
        if args.posted_usd is None or args.pending_usd is None:
            parser.error("budget requires --posted-usd and --pending-usd")
        print(json.dumps(budget_gate(args.posted_usd, args.pending_usd), indent=2))
        return
    if not args.bench_id or not args.eval_id or not args.cloud_runtime_hash:
        parser.error("report requires --bench-id, --eval-id, and --cloud-runtime-hash")
    client = checked_client()
    report = report_eval(client, project_id(client), args.bench_id,
                         args.eval_id, args.cloud_runtime_hash)
    output = args.output or REPORT
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(output.resolve()),
                      "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
