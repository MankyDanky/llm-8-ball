"""Small, repeatable action-diversity calibration on exact v11 states.

``plan`` and ``report`` make no cloud resources. ``upload`` creates a separate
immutable spec with exactly the first 15 test states (one per scenario), built
from the byte-identical v11 runtime. ``submit`` creates one 120-rollout
evaluation for a temperature. It never trains or changes the playable bot.

    uv run python decision_v11_calibrate.py plan
    uv run python decision_v11_calibrate.py upload
    uv run python decision_v11_calibrate.py submit --temperature 1.5
    uv run python decision_v11_calibrate.py report --run-id evr_...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client
from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.dataset import load_pilot_state
from decision_v11.packaging import stage_runtime
from decision_v11.spec import build_spec
from decision_v11.constants import STEP49_DEPLOYMENT_ID, SECRET_NAME
from decision_v11_run import (INFERENCE, MODEL, ORG,
                              SOURCE_CHECKPOINT_ID,
                              checked_client, project_id, runtime_digest,
                              _audit_reward)
from physics_v3.schema import parse_shot


SPEC_NAME = "eight-ball-decision-v11-action-diversity-calibration"
RUNTIME_DIGEST = "900721fad43e5d0109993f99f4f6b35ae946106426c1f2f644691d08211b4928"
STATE = Path(__file__).with_name(".trajectory-decision-v11-calibration-state.json")
TASKS = 15  # One complete cycle of the 15 v10/v11 scenarios.
REPEATS = 8
TEMPERATURES = (1.0, 1.5, 2.0)
REPORT_SPAN = 0.02  # Material within-task reward variation.
SMOKE_USD_PER_TASK = (0.00288884 + 0.0310) / 4
TASK_COMMAND = re.compile(
    r"python -u -m decision_v11\.harness --task-id (\d+) --split (train|test) "
    r"--deployment-id (dpy_[A-Za-z0-9]+)"
)


def build_calibration_spec() -> BenchmarkSpec:
    """Select explicit IDs rather than trusting val_num_tasks random sampling."""
    original = build_spec(train_count=TASKS, test_count=TASKS)
    scenarios = [load_pilot_state(index, "test")["scenario"] for index in range(TASKS)]
    if len(set(scenarios)) != TASKS:
        raise RuntimeError("First 15 test IDs are not one per scenario")
    return BenchmarkSpec(
        name=SPEC_NAME,
        description=("Exact first 15 decision-v11 development states, one per "
                     "scenario, with the same frozen step-49 continuation, "
                     "full-control shot schema, reward, and staged runtime. "
                     "Eight repeated rollouts per state measure action diversity."),
        runtime=original.runtime,
        tasks=original.tasks,
    )


def _staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v11-calibration-") as directory:
        return runtime_digest(stage_runtime(directory))


def _read_state() -> dict:
    if not STATE.exists():
        return {}
    state = json.loads(STATE.read_text())
    if not isinstance(state, dict):
        raise RuntimeError("Malformed local calibration state")
    return state


def _write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def task_map(client: Client, bench_id: str, split: str) -> dict[str, int]:
    if split not in {"train", "test"} or client.specs.retrieve(bench_id).name != SPEC_NAME:
        raise RuntimeError("Calibration spec name or split differs")
    mapping: dict[str, int] = {}
    runtimes: set[str] = set()
    for item in client.specs.tasks.list(bench_id, split=split, limit=100):
        match = TASK_COMMAND.fullmatch(item.run_command or "")
        if (match is None or match.group(2) != split or
                match.group(3) != STEP49_DEPLOYMENT_ID or
                not item.env_vars or SECRET_NAME not in item.env_vars or
                item.split != split or not item.task_id or
                item.task_id in mapping or not item.runtime_id):
            raise RuntimeError(f"Wrong calibration {split} task {item.task_id}")
        index = int(match.group(1))
        if index not in range(TASKS) or item.label != f"decision-v11-{split}-{index:06d}":
            raise RuntimeError(f"Unexpected calibration task index {index}")
        mapping[item.task_id] = index
        runtimes.add(item.runtime_id)
    if (len(mapping) != TASKS or set(mapping.values()) != set(range(TASKS)) or
            len(runtimes) != 1):
        raise RuntimeError(f"Calibration {split} manifest is incomplete or mixed-runtime")
    return mapping


def calibration_bench_id(client: Client) -> str:
    if _staged_digest() != RUNTIME_DIGEST:
        raise RuntimeError("Local v11 runtime changed from the vetted staged bytes")
    state = _read_state()
    bench_id = state.get("bench_id")
    if not bench_id or state.get("runtime_digest") != RUNTIME_DIGEST:
        raise RuntimeError("Upload the exact 15-state calibration spec first")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError("Calibration spec upload has not finished")
    train_map = task_map(client, bench_id, "train")
    test_map = task_map(client, bench_id, "test")
    train_runtimes = {item.runtime_id for item in client.specs.tasks.list(
        bench_id, split="train", limit=100)}
    test_runtimes = {item.runtime_id for item in client.specs.tasks.list(
        bench_id, split="test", limit=100)}
    if len(train_map) != TASKS or len(test_map) != TASKS or train_runtimes != test_runtimes:
        raise RuntimeError("Calibration train/test tasks use different runtimes")
    return bench_id


def upload() -> None:
    client = checked_client()
    project = project_id(client)
    if _staged_digest() != RUNTIME_DIGEST:
        raise RuntimeError("Local v11 runtime changed from the vetted staged bytes")
    state = _read_state()
    if state.get("bench_id"):
        bench_id = calibration_bench_id(client)
    else:
        with tempfile.TemporaryDirectory(prefix="pool-v11-calibration-upload-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != RUNTIME_DIGEST:
                raise RuntimeError("Runtime changed during upload staging")
            key = str(uuid5(NAMESPACE_URL, f"{SPEC_NAME}:{RUNTIME_DIGEST}:15+15"))
            if state.get("operation_id"):
                operation = get_operation(client, state["operation_id"])
            else:
                operation = start_push(client, build_calibration_spec(),
                                       agent_id=project, root=root,
                                       build_images=True, idempotency_key=key)
                state = {"runtime_digest": RUNTIME_DIGEST,
                         "operation_id": operation.id}
                _write_state(state)
            try:
                result = operation.result(timeout=45 * 60)
            except TimeoutError:
                print("Upload still running; rerun upload to reconnect")
                return
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError("Upload finished without a spec ID")
            state["bench_id"] = bench_id
            _write_state(state)
        calibration_bench_id(client)
    print(json.dumps({"bench_id": bench_id,
                      "url": PlatformLinks(ORG).spec(project, bench_id),
                      "test_task_indices": list(range(TASKS)),
                      "runtime_digest": RUNTIME_DIGEST}, indent=2))


def options(temperature: float) -> dict:
    if temperature not in TEMPERATURES:
        raise ValueError(f"Temperature must be one of {TEMPERATURES}")
    return {
        **INFERENCE,
        "temperature": temperature,
        "top_p": 1.0,
        "val_num_tasks": TASKS,
        "val_trajectories_per_task": REPEATS,
        "val_max_concurrent_trajectories": 24,
    }


def submit(temperature: float) -> None:
    client = checked_client()
    bench_id = calibration_bench_id(client)
    request = (f"8-ball-v11-calibration:{bench_id}:"
               f"{SOURCE_CHECKPOINT_ID}:temp={temperature:.1f}:"
               f"tasks={TASKS}:repeats={REPEATS}")
    receipt = client.evals.create(
        bench_id=bench_id,
        base_model_slug=MODEL,
        parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
        task_split="test",
        options=options(temperature),
        display_name=f"8-ball v11 action diversity temp {temperature:.1f}",
        idempotency_key=str(uuid5(NAMESPACE_URL, request)),
    )
    print(json.dumps({
        "run_id": receipt.eval_run_id,
        "temperature": temperature,
        "url": PlatformLinks(ORG).evaluation(receipt.eval_run_id),
        "expected_rollouts": TASKS * REPEATS,
    }, indent=2))


def _reward_rows(client: Client, run_id: str) -> list:
    # The SDK page iterator handles pagination and preserves repeated task IDs.
    return list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))


def canonical_valid_action(raw: str, state: dict) -> str:
    """Normalize a full v3 physical shot, including intent and called pocket."""
    shot = parse_shot(raw, state)
    return json.dumps(shot.payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def report(run_id: str) -> dict:
    client = checked_client()
    project = project_id(client)
    bench_id = calibration_bench_id(client)
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.total_rollouts != TASKS * REPEATS or
            progress.total_rollouts != TASKS * REPEATS or
            progress.remaining_rollouts != 0):
        raise RuntimeError("Calibration run is unfinished or has a wrong identity")
    temperature = run.options.temperature
    for key, expected in options(temperature).items():
        if getattr(run.options, key, None) != expected:
            raise RuntimeError(f"Calibration option {key} differs")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != TASKS or
            selection.available_task_count != TASKS):
        raise RuntimeError("Calibration used an unexpected task selection")
    live = progress.live
    if (live is None or live.scored_rollouts != TASKS * REPEATS or
            any(getattr(live, key, None) != 0 for key in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Calibration has ungraded or unfinished attempts")

    mapping = task_map(client, bench_id, "test")
    rewards = _reward_rows(client, run_id)
    if len(rewards) != TASKS * REPEATS or len({r.trajectory_id for r in rewards}) != len(rewards):
        raise RuntimeError("Calibration is missing repeated rewards")

    def audit_sample(item) -> tuple[str, dict]:
        if item.task_id not in mapping:
            raise RuntimeError("Reward belongs to a foreign task")
        index = mapping[item.task_id]
        native = _audit_reward(client, item, index)
        trajectory = client.trajectories.retrieve(item.trajectory_id, include_steps=True)
        if len(trajectory.steps or []) != 1:
            raise RuntimeError("Expected exactly one trainable model turn")
        assistants = [message.content for message in trajectory.steps[0].messages or []
                      if message.role == "assistant"]
        if len(assistants) != 1 or not isinstance(assistants[0], str):
            raise RuntimeError("Missing actor action text")
        state = load_pilot_state(index, "test")
        try:
            action = canonical_valid_action(assistants[0], state)
        except (ValueError, KeyError, TypeError) as exc:
            if native["schema_valid"]:
                raise RuntimeError("Native-valid action cannot be parsed locally") from exc
            action = None
        else:
            if not native["schema_valid"]:
                raise RuntimeError("Native-invalid action parsed as a legal shot locally")
        return item.task_id, {
            "reward": native["reward"],
            "schema_valid": native["schema_valid"],
            "scenario": state["scenario"],
            "canonical_action": action,
            "frozen_invalid_forfeits": native["frozen_invalid_forfeits"],
        }

    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as executor:
        for task_id, sample in executor.map(audit_sample, rewards):
            groups[task_id].append(sample)
    if len(groups) != TASKS or any(len(rows) != REPEATS for rows in groups.values()):
        raise RuntimeError("Each selected state must have exactly eight grades")

    per_task = []
    for task_id, rows in sorted(groups.items()):
        values = [row["reward"] for row in rows]
        span = max(values) - min(values)
        per_task.append({
            "task_id": task_id,
            "scenario": rows[0]["scenario"],
            "reward_min": min(values), "reward_max": max(values),
            "reward_span": round(span, 6),
            "reward_varies": span > 1e-9,
            "material_reward_varies": span >= REPORT_SPAN,
            "unique_valid_actions": len({row["canonical_action"] for row in rows
                                         if row["canonical_action"] is not None}),
            "invalid_actions": sum(not row["schema_valid"] for row in rows),
            "frozen_invalid_forfeits": sum(row["frozen_invalid_forfeits"] for row in rows),
        })
    flat = [row for rows in groups.values() for row in rows]
    result = {
        "run_id": run_id,
        "url": PlatformLinks(ORG).evaluation(run_id),
        "temperature": temperature,
        "completed_native_rollouts": len(flat),
        "mean_reward": round(mean(row["reward"] for row in flat), 6),
        "groups": TASKS,
        "groups_with_multiple_valid_actions": sum(
            row["unique_valid_actions"] > 1 for row in per_task),
        "groups_with_any_reward_variation": sum(row["reward_varies"] for row in per_task),
        "groups_with_material_reward_variation": sum(row["material_reward_varies"] for row in per_task),
        "material_reward_span_threshold": REPORT_SPAN,
        "invalid_actions": sum(not row["schema_valid"] for row in flat),
        "frozen_invalid_forfeits": sum(row["frozen_invalid_forfeits"] for row in flat),
        "per_task": per_task,
    }
    if not math.isclose(run.reward_mean, result["mean_reward"], abs_tol=1e-5):
        raise RuntimeError("Native reward mean differs from the run aggregate")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    sub.add_parser("upload")
    submit_parser = sub.add_parser("submit")
    submit_parser.add_argument("--temperature", type=float, choices=TEMPERATURES,
                               required=True)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        build_calibration_spec()
        digest = _staged_digest()
        if digest != RUNTIME_DIGEST:
            raise RuntimeError("Local v11 runtime changed from the vetted staged bytes")
        print(json.dumps({
            "spec_name": SPEC_NAME,
            "original_v11_bench_id": "bm_6274194a05544292be89f5674e4821b9",
            "runtime_digest": digest,
            "expected_runtime_digest": RUNTIME_DIGEST,
            "fixed_test_task_indices": list(range(TASKS)),
            "test_scenarios": [load_pilot_state(i, "test")["scenario"] for i in range(TASKS)],
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "temperatures": TEMPERATURES,
            "tasks_per_temperature": TASKS,
            "trajectories_per_task": REPEATS,
            "rollouts_per_temperature": TASKS * REPEATS,
            "total_rollouts": TASKS * REPEATS * len(TEMPERATURES),
            "smoke_rate_estimate_usd": round(SMOKE_USD_PER_TASK * TASKS * REPEATS * len(TEMPERATURES), 2),
            "threefold_cost_allowance_usd": round(3 * SMOKE_USD_PER_TASK * TASKS * REPEATS * len(TEMPERATURES), 2),
            "note": "Estimate includes separate frozen-token pricing, not a hard provider spend cap.",
        }, indent=2))
    elif args.command == "upload":
        upload()
    elif args.command == "submit":
        submit(args.temperature)
    else:
        print(json.dumps(report(args.run_id), indent=2))


if __name__ == "__main__":
    main()
