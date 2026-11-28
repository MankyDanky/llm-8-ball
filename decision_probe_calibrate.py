"""Prepare, submit, and strictly audit a detached managed two-probe eval.

``plan`` is offline. ``upload`` creates only a calibration spec. ``submit``
creates only an evaluation on that spec; it does not train or deploy a model.
``report`` requires every unique test task to have a native ENV_DONE grade.

    uv run python decision_probe_calibrate.py plan --repeats 2
    uv run python decision_probe_calibrate.py upload --repeats 2
    uv run python decision_probe_calibrate.py submit --repeats 2
    uv run python decision_probe_calibrate.py report --repeats 2 --run-id evr_... \
        --output decision_probe_managed_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from pathlib import Path
from statistics import mean
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from decision_probe_calibration.audit import _close, audit_case
from decision_probe_calibration.packaging import stage_runtime
from decision_probe_calibration.spec import (PROTOCOL_ID, REPEAT_OPTIONS, STATES,
                                             build_spec, spec_name)
from decision_v10.dataset import load_pilot_state
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              checked_client, project_id, runtime_digest,
                              verify_deployment)
from decision_probe_v1 import (INPUT_USD_PER_MILLION,
                               OUTPUT_USD_PER_MILLION, plan as local_plan)


STATE_BASE = Path(__file__).parent
REWARD_COMPONENT = "decision_probe_v2_final"
MATERIAL_SPAN = 0.02
TASK_COMMAND = re.compile(
    r"python -u -m decision_probe_calibration\.harness "
    r"--state-id (\d+) --repeat-id (\d+) --split (train|test) "
    r"--deployment-id (dpy_[A-Za-z0-9]+)"
)
INFERENCE_BASE = {
    "reasoning_effort": "off",
    "temperature": 1.0,
    "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 12,
}


def inference(repeats: int) -> dict:
    spec_name(repeats)
    return {**INFERENCE_BASE, "val_num_tasks": STATES * repeats}


def state_path(repeats: int) -> Path:
    spec_name(repeats)
    return STATE_BASE / f".trajectory-probe-managed-calibration-r{repeats}-state.json"


def _state(repeats: int) -> dict:
    path = state_path(repeats)
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError("Malformed probe calibration launcher state")
    return value


def _write_state(repeats: int, value: dict) -> None:
    path = state_path(repeats)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-probe-managed-digest-") as directory:
        return runtime_digest(stage_runtime(directory))


def task_map(client: Client, bench_id: str, split: str,
             *, repeats: int) -> dict[str, tuple[int, int]]:
    if split not in {"train", "test"} or client.specs.retrieve(bench_id).name != spec_name(repeats):
        raise RuntimeError("Probe spec name or split differs")
    mapping = {}
    runtimes = set()
    for item in client.specs.tasks.list(bench_id, split=split, limit=100):
        match = TASK_COMMAND.fullmatch(item.run_command or "")
        if (match is None or match.group(3) != split or
                match.group(4) != STEP49_DEPLOYMENT_ID or
                not item.env_vars or SECRET_NAME not in item.env_vars or
                item.split != split or not item.task_id or
                item.task_id in mapping or not item.runtime_id):
            raise RuntimeError(f"Unexpected probe {split} task")
        state_id, repeat_id = int(match.group(1)), int(match.group(2))
        if (state_id not in range(STATES) or
                repeat_id not in range(repeats if split == "test" else 1) or
                item.label != f"probe-v2-{split}-s{state_id:02d}-r{repeat_id:02d}"):
            raise RuntimeError("Probe task identity differs from manifest")
        mapping[item.task_id] = (state_id, repeat_id)
        runtimes.add(item.runtime_id)
    expected = {(i, r) for i in range(STATES)
                for r in range(repeats if split == "test" else 1)}
    if (set(mapping.values()) != expected or len(mapping) != len(expected) or
            len(runtimes) != 1):
        raise RuntimeError(f"Probe {split} tasks are incomplete or mixed-runtime")
    return mapping


def uploaded_bench_id(client: Client, *, repeats: int) -> str:
    value = _state(repeats)
    digest = staged_digest()
    bench_id = value.get("bench_id")
    if not bench_id or value.get("runtime_digest") != digest:
        raise RuntimeError("Upload the exact current probe calibration runtime first")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError("Probe calibration spec is not ready")
    task_map(client, bench_id, "train", repeats=repeats)
    task_map(client, bench_id, "test", repeats=repeats)
    return bench_id


def upload(repeats: int) -> dict:
    client = checked_client()
    project = project_id(client)
    value = _state(repeats)
    digest = staged_digest()
    if value.get("bench_id"):
        bench_id = uploaded_bench_id(client, repeats=repeats)
    else:
        with tempfile.TemporaryDirectory(prefix="pool-probe-managed-upload-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != digest:
                raise RuntimeError("Probe runtime changed during staging")
            key = str(uuid5(NAMESPACE_URL,
                            f"{spec_name(repeats)}:{digest}:15+{STATES * repeats}"))
            if value.get("operation_id"):
                if value.get("runtime_digest") != digest:
                    raise RuntimeError("Pending upload has a different runtime digest")
                operation = get_operation(client, value["operation_id"])
            else:
                operation = start_push(client, build_spec(repeats=repeats), agent_id=project,
                                       root=root, build_images=True,
                                       idempotency_key=key)
                value = {"runtime_digest": digest,
                         "operation_id": operation.id}
                _write_state(repeats, value)
            try:
                result = operation.result(timeout=45 * 60)
            except TimeoutError:
                return {"operation_id": operation.id, "status": "upload_pending",
                        "runtime_digest": digest}
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError("Probe upload finished without a spec ID")
            value["bench_id"] = bench_id
            _write_state(repeats, value)
        uploaded_bench_id(client, repeats=repeats)
    return {"bench_id": bench_id, "runtime_digest": digest,
            "url": PlatformLinks(ORG).spec(project, bench_id)}


def submit(repeats: int) -> dict:
    client = checked_client()
    project = project_id(client)
    verify_deployment(client, project)
    bench_id = uploaded_bench_id(client, repeats=repeats)
    key = str(uuid5(NAMESPACE_URL,
                    f"{spec_name(repeats)}:{bench_id}:{SOURCE_CHECKPOINT_ID}:"
                    f"temp1.0:{STATES * repeats}-unique-tasks"))
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=MODEL,
        parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
        task_split="test", options=inference(repeats),
        display_name=f"8-ball two-probe managed calibration, 15x{repeats}",
        idempotency_key=key,
    )
    value = _state(repeats)
    value["run_id"] = receipt.eval_run_id
    _write_state(repeats, value)
    return {"run_id": receipt.eval_run_id,
            "url": PlatformLinks(ORG).evaluation(receipt.eval_run_id),
            "expected_rollouts": STATES * repeats,
            "detached_cloud_run": True}


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[math.ceil(0.95 * len(values)) - 1], 3)


def summarize(rows: list[dict], *, repeats: int) -> dict:
    spec_name(repeats)
    expected_count = STATES * repeats
    if (len(rows) != expected_count or
            len({(r["state_id"], r["repeat_id"]) for r in rows}) != expected_count):
        raise RuntimeError("Report lacks one native row for every state/repeat")
    by_state = {index: [row for row in rows if row["state_id"] == index]
                for index in range(STATES)}
    per_state = []
    for index, cases in by_state.items():
        if len(cases) != repeats or {r["repeat_id"] for r in cases} != set(range(repeats)):
            raise RuntimeError("A pinned state has missing or duplicate repeats")
        action_rewards: dict[str, list[float]] = {}
        for row in cases:
            if row["final_valid"] and row["final_action_sha256"]:
                action_rewards.setdefault(row["final_action_sha256"], []).append(
                    row["final_reward"])
        action_means = [mean(values) for values in action_rewards.values()]
        valid_span = max(action_means) - min(action_means) if len(action_means) >= 2 else 0.0
        per_state.append({
            "state_id": index, "scenario": cases[0]["scenario"],
            "unique_valid_final_actions": len(action_means),
            "final_reward_span_all": round(max(r["final_reward"] for r in cases) -
                                           min(r["final_reward"] for r in cases), 6),
            "valid_distinct_action_reward_span": round(valid_span, 6),
            "material_valid_distinct_action_span": valid_span >= MATERIAL_SPAN,
            "final_invalid": sum(not r["final_valid"] for r in cases),
            "mean_final_reward": round(mean(r["final_reward"] for r in cases), 6),
            "mean_first_probe_reward": round(mean(r["first_probe_reward"] for r in cases), 6),
        })
    final_mean = mean(row["final_reward"] for row in rows)
    first_mean = mean(row["first_probe_reward"] for row in rows)
    actor_reported = sum(row["actor_usage_reported_calls"] for row in rows)
    frozen_calls = sum(row["frozen_calls"] for row in rows)
    frozen_reported = sum(row["frozen_usage_reported_calls"] for row in rows)
    prompt = sum(row["actor_prompt_tokens_when_reported"] +
                 row["frozen_prompt_tokens_when_reported"] for row in rows)
    completion = sum(row["actor_completion_tokens_when_reported"] +
                     row["frozen_completion_tokens_when_reported"] for row in rows)
    complete_usage = actor_reported == 3 * expected_count and frozen_reported == frozen_calls
    estimated_deployment_cost = (
        round((prompt * INPUT_USD_PER_MILLION +
               completion * OUTPUT_USD_PER_MILLION) / 1_000_000, 4)
        if complete_usage else None)
    material = sum(row["material_valid_distinct_action_span"] for row in per_state)
    final_valid = sum(row["final_valid"] for row in rows)
    return {
        "completed_native_env_done_rollouts": len(rows),
        "states": STATES, "repeats_per_state": repeats,
        "final_valid": final_valid,
        "first_probe_valid": sum(row["probe_valid"][0] for row in rows),
        "mean_final_reward": round(final_mean, 6),
        "mean_first_probe_reward": round(first_mean, 6),
        "mean_final_minus_first": round(final_mean - first_mean, 6),
        "first_probe_full_game_reused": sum(
            row["first_probe_full_game_reused"] for row in rows),
        "states_with_material_valid_action_variation": material,
        "material_span_threshold": MATERIAL_SPAN,
        "p95_actor_move_elapsed_seconds": _p95([
            row["actor_move_elapsed_seconds"] for row in rows]),
        "p95_actor_call_latency_seconds": _p95([
            value for row in rows for value in row["actor_call_latencies_seconds"]]),
        "p95_frozen_continuation_elapsed_seconds": _p95([
            row["frozen_elapsed_seconds"] for row in rows]),
        "p95_whole_rollout_elapsed_seconds": _p95([
            row["wall_elapsed_seconds"] for row in rows]),
        "actor_calls": 3 * expected_count,
        "actor_usage_reported_calls": actor_reported,
        "frozen_calls": frozen_calls,
        "frozen_usage_reported_calls": frozen_reported,
        "prompt_tokens_when_reported": prompt,
        "completion_tokens_when_reported": completion,
        "deployment_token_usage_complete": complete_usage,
        "estimated_deployment_token_cost_usd": estimated_deployment_cost,
        "estimated_cost_excludes_managed_eval_compute": True,
        "gate": {
            "all_native_graded": True,
            "all_final_actions_valid": final_valid == expected_count,
            "material_states_at_least_8_of_15": material >= 8,
            "mean_final_exceeds_first_probe": final_mean > first_mean,
        },
        "per_state": per_state,
    }


def report(run_id: str, *, repeats: int) -> dict:
    spec_name(repeats)
    expected_count = STATES * repeats
    client = checked_client()
    project = project_id(client)
    bench_id = uploaded_bench_id(client, repeats=repeats)
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.total_rollouts != expected_count or run.reward_mean is None or
            progress.total_rollouts != expected_count or
            progress.remaining_rollouts != 0):
        raise RuntimeError("Managed probe calibration is incomplete or mismatched")
    for key, requested in inference(repeats).items():
        if getattr(run.options, key, None) != requested:
            raise RuntimeError(f"Managed probe inference option {key} differs")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != expected_count or
            selection.available_task_count != expected_count):
        raise RuntimeError("Managed probe selected the wrong test cohort")
    live = progress.live
    if (live is None or live.scored_rollouts != expected_count or
            any(getattr(live, key, None) != 0 for key in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Managed probe run has ungraded attempts")
    mapping = task_map(client, bench_id, "test", repeats=repeats)
    native = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(native) != expected_count or
            {item.task_id for item in native} != set(mapping) or
            len({item.trajectory_id for item in native}) != expected_count):
        raise RuntimeError("Managed probe run lacks unique native task rewards")
    rows = []
    for item in native:
        state_id, repeat_id = mapping[item.task_id]
        state = load_pilot_state(state_id, "test")
        actor = client.trajectories.retrieve(
            item.trajectory_id, include_steps=True,
            include_reward_components=True)
        components = actor.reward_components or []
        if len(components) != 1:
            raise RuntimeError("Actor lacks one native reward component")
        try:
            explanation = json.loads(components[0].explanation)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Actor reward explanation is malformed") from exc
        frozen_id = explanation.get("frozen_trajectory_id")
        if not isinstance(frozen_id, str) or not frozen_id:
            raise RuntimeError("Actor reward lacks frozen trajectory ID")
        frozen = client.trajectories.retrieve(frozen_id)
        rows.append(audit_case(item, actor, frozen, state=state,
                               state_id=state_id, repeat_id=repeat_id))
    summary = summarize(rows, repeats=repeats)
    _close(run.reward_mean, summary["mean_final_reward"],
           "native run reward mean", tolerance=1e-5)
    return {"version": "decision-probe-v2-managed-calibration-report",
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "url": PlatformLinks(ORG).evaluation(run_id),
            "bench_id": bench_id,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "summary": summary,
            "cases": sorted(rows, key=lambda row: (row["state_id"], row["repeat_id"]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "upload", "submit"):
        entry = sub.add_parser(command)
        entry.add_argument("--repeats", type=int, choices=REPEAT_OPTIONS,
                           default=2)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--repeats", type=int,
                               choices=REPEAT_OPTIONS, required=True)
    report_parser.add_argument("--run-id", required=True)
    report_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        spec = build_spec(repeats=args.repeats)
        estimate = local_plan(states=STATES, repeats=args.repeats)
        print(json.dumps({
            "spec_name": spec.name,
            "protocol_id": PROTOCOL_ID,
            "runtime_digest": staged_digest(),
            "test_tasks": STATES * args.repeats,
            "train_placeholder_tasks": STATES,
            "test_states": [{"id": i,
                             "scenario": load_pilot_state(i, "test")["scenario"]}
                            for i in range(STATES)],
            "repeat_ids": list(range(args.repeats)),
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "inference": inference(args.repeats),
            "estimated_calls_and_tokens": estimate,
            "native_reward": REWARD_COMPONENT,
            "no_cloud_resource_created": True,
        }, indent=2))
    elif args.command == "upload":
        print(json.dumps(upload(args.repeats), indent=2))
    elif args.command == "submit":
        print(json.dumps(submit(args.repeats), indent=2))
    else:
        result = report(args.run_id, repeats=args.repeats)
        if args.output:
            output = args.output.resolve()
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(result, indent=2,
                                            allow_nan=False) + "\n")
            os.replace(temporary, output)
            print(json.dumps({"report": str(output),
                              "summary": result["summary"]}, indent=2))
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
