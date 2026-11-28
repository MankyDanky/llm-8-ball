"""Read-only v11 calibration audit and hypothetical v12 reward replay.

Only completed, all-native decision-v11 calibration evaluations are accepted.
Every valid actor shot is replayed in a subprocess using the byte-pinned v11
staged Game.play/physics runtime plus the v12 reward modules. The replayed
first event must exactly equal its native v11 reward explanation. Invalid
actor shots are strict zeroes and have no physical shot to replay.

    uv run python decision_v12_counterfactual.py --run-id evr_...
    uv run python decision_v12_counterfactual.py --run-id evr_... --run-id evr_...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks

import decision_v11_calibrate as calibration
from decision_v10.dataset import load_pilot_state
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              _audit_reward, checked_client, project_id)
from decision_v12.packaging import stage_runtime as stage_v12_runtime


SPAN_EPSILON = 1e-9


def require_complete_run(client: Client, run_id: str) -> tuple[object, dict, list]:
    """Reject partial, failed, foreign, or mixed calibration cohorts."""
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    expected = calibration.TASKS * calibration.REPEATS
    if (run.status != "completed" or run.total_rollouts != expected or
            progress.total_rollouts != expected or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != expected or
            any(getattr(live, key, None) != 0 for key in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError(f"{run_id}: calibration evaluation is incomplete or failed")

    project = project_id(client)
    bench_id = calibration.calibration_bench_id(client)
    if (run.agent_id != project or run.bench_id != bench_id or
            run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID):
        raise RuntimeError(f"{run_id}: calibration identity differs")
    temperature = run.options.temperature
    for key, expected_value in calibration.options(temperature).items():
        if getattr(run.options, key, None) != expected_value:
            raise RuntimeError(f"{run_id}: calibration option {key} differs")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != calibration.TASKS or
            selection.available_task_count != calibration.TASKS):
        raise RuntimeError(f"{run_id}: calibration task selection differs")

    mapping = calibration.task_map(client, bench_id, "test")
    rows = calibration._reward_rows(client, run_id)
    counts = Counter(row.task_id for row in rows)
    if (len(rows) != expected or
            len({row.trajectory_id for row in rows}) != expected or
            set(counts) != set(mapping) or
            any(value != calibration.REPEATS for value in counts.values())):
        raise RuntimeError(f"{run_id}: missing, duplicate, or foreign native rewards")
    return run, mapping, rows


def audit_sample(client: Client, item: object, index: int) -> dict:
    """Read one native grade, its one actor turn, and its recorded outcome."""
    native = _audit_reward(client, item, index)
    trajectory = client.trajectories.retrieve(
        item.trajectory_id, include_steps=True, include_reward_components=True)
    steps = trajectory.steps or []
    if (trajectory.status != "completed" or
            trajectory.termination_reason != "ENV_DONE" or
            trajectory.task_id not in (None, item.task_id) or
            trajectory.num_steps != 1 or len(steps) != 1):
        raise RuntimeError(f"{item.trajectory_id}: expected one completed actor turn")
    messages = steps[0].messages or []
    if [message.role for message in messages] != ["system", "user", "assistant"]:
        raise RuntimeError(f"{item.trajectory_id}: actor turn messages differ")
    raw = messages[2].content
    if not isinstance(raw, str):
        raise RuntimeError(f"{item.trajectory_id}: missing actor shot text")
    components = trajectory.reward_components or []
    if len(components) != 1:
        raise RuntimeError(f"{item.trajectory_id}: missing native explanation")
    try:
        summary = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{item.trajectory_id}: malformed native explanation") from exc
    state = load_pilot_state(index, "test")
    if (summary.get("state_sha256") != state["state_sha256"] or
            summary.get("winner") != native["winner"] or
            summary.get("schema_valid") is not native["schema_valid"] or
            not math.isclose(summary.get("reward"), native["reward"], abs_tol=1e-9)):
        raise RuntimeError(f"{item.trajectory_id}: native explanation changed")

    try:
        canonical = calibration.canonical_valid_action(raw, state)
    except (ValueError, KeyError, TypeError) as exc:
        if native["schema_valid"]:
            raise RuntimeError(f"{item.trajectory_id}: native-valid shot fails local parser") from exc
        canonical = None
    else:
        if not native["schema_valid"]:
            raise RuntimeError(f"{item.trajectory_id}: native-invalid shot parses locally")
    if native["schema_valid"] and not isinstance(summary.get("first_event"), dict):
        raise RuntimeError(f"{item.trajectory_id}: native event absent")
    if not native["schema_valid"] and summary.get("first_event") is not None:
        raise RuntimeError(f"{item.trajectory_id}: invalid action has a physical event")
    return {
        "trajectory_id": item.trajectory_id,
        "task_id": item.task_id,
        "index": index,
        "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "raw": raw if native["schema_valid"] else None,
        "canonical_action": canonical,
        "schema_valid": native["schema_valid"],
        "outcome": float(native["winner"] == state["turn"]),
        "first_event_v11": summary.get("first_event"),
        "reward_v11": native["reward"],
        "reward_v12": 0.0 if not native["schema_valid"] else None,
    }


def replay_valid_shots(records: list[dict]) -> list[dict]:
    """Run the actual shots in isolated, staged guarded Game.play physics."""
    valid = [row for row in records if row["schema_valid"]]
    if not valid:
        return []
    if calibration._staged_digest() != calibration.RUNTIME_DIGEST:
        raise RuntimeError("Pinned decision-v11 runtime bytes changed")
    payload = [{key: row[key] for key in ("trajectory_id", "index", "raw", "outcome")}
               for row in valid]
    with tempfile.TemporaryDirectory(prefix="pool-v12-replay-") as directory:
        root = stage_v12_runtime(directory)
        env = os.environ | {
            "PYTHONPATH": f"{root}:{root / 'physics_v2'}",
            "NUMBA_CPU_NAME": "generic",
            "NUMBA_CACHE_DIR": str(root / ".numba-cache"),
        }
        result = subprocess.run(
            [sys.executable, "-m", "decision_v12.counterfactual_worker"],
            input=json.dumps(payload, separators=(",", ":")),
            text=True, capture_output=True, cwd=root, env=env,
            timeout=300, check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            "Guarded local replay failed: " + result.stderr[-3000:])
    try:
        replayed = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("Guarded local replay returned non-JSON") from exc
    if not isinstance(replayed, list) or len(replayed) != len(valid):
        raise RuntimeError("Guarded local replay returned incomplete results")
    return replayed


def attach_replays(records: list[dict], replayed: list[dict]) -> None:
    """Accept a counterfactual only if its native first event matches exactly."""
    expected = {row["trajectory_id"]: row for row in records if row["schema_valid"]}
    if (len(expected) != len(replayed) or
            len({row.get("trajectory_id") for row in replayed}) != len(replayed)):
        raise RuntimeError("Guarded replay IDs are missing or duplicated")
    for result in replayed:
        trajectory_id = result.get("trajectory_id")
        row = expected.get(trajectory_id)
        if row is None:
            raise RuntimeError("Guarded replay has a foreign trajectory")
        if (result.get("index") != row["index"] or
                result.get("state_sha256") != row["state_sha256"] or
                result.get("first_event") != row["first_event_v11"]):
            raise RuntimeError(f"{trajectory_id}: guarded first event differs from native v11")
        value = result.get("reward_v12")
        details = result.get("reward_details_v12")
        if (type(value) not in (int, float) or not math.isfinite(value) or
                not 0.0 <= value <= 1.0 or not isinstance(details, dict)):
            raise RuntimeError(f"{trajectory_id}: invalid v12 replay reward")
        event = result["first_event"]
        if event["foul"]:
            expected_reward = 0.0
        elif details.get("kind") == "legal_eight":
            expected_reward = 1.0
        else:
            quality = details.get("immediate_quality")
            if type(quality) not in (int, float) or not 0 <= quality <= 1:
                raise RuntimeError(f"{trajectory_id}: missing first-shot quality")
            expected_reward = round(0.75 * row["outcome"] + 0.25 * quality, 6)
        if not math.isclose(value, expected_reward, abs_tol=1e-9):
            raise RuntimeError(f"{trajectory_id}: v12 reward formula differs")
        row["reward_v12"] = value
        row["quality_kind_v12"] = details.get("kind")
    if any(row["reward_v12"] is None for row in records):
        raise RuntimeError("Some native actor shots were not replayed")


def summarize(records: list[dict], *, expected_tasks: int, repeats: int) -> dict:
    """Compare within-state reward span and zero-signal groups."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        if row["reward_v12"] is None:
            raise RuntimeError("Missing counterfactual reward")
        groups[row["task_id"]].append(row)
    if len(groups) != expected_tasks or any(len(rows) != repeats for rows in groups.values()):
        raise RuntimeError("Within-state rollout groups are incomplete")
    per_state = []
    for task_id, rows in sorted(groups.items(), key=lambda pair: pair[1][0]["index"]):
        if len({row["index"] for row in rows}) != 1:
            raise RuntimeError("One task ID maps to multiple pinned states")
        v11 = [row["reward_v11"] for row in rows]
        v12 = [row["reward_v12"] for row in rows]
        span11, span12 = max(v11) - min(v11), max(v12) - min(v12)
        per_state.append({
            "task_id": task_id,
            "state_index": rows[0]["index"],
            "scenario": rows[0]["scenario"],
            "valid_actor_shots": sum(row["schema_valid"] for row in rows),
            "unique_valid_actions": len({row["canonical_action"] for row in rows
                                         if row["canonical_action"] is not None}),
            "v11_span": round(span11, 6),
            "v12_span": round(span12, 6),
            "v11_no_signal": span11 <= SPAN_EPSILON,
            "v12_no_signal": span12 <= SPAN_EPSILON,
            "v11_material_signal": span11 >= calibration.REPORT_SPAN,
            "v12_material_signal": span12 >= calibration.REPORT_SPAN,
        })
    return {
        "native_rollouts": len(records),
        "valid_replayed_actor_shots": sum(row["schema_valid"] for row in records),
        "invalid_actor_shots_scored_zero": sum(not row["schema_valid"] for row in records),
        "states": len(per_state),
        "repeats_per_state": repeats,
        "material_span_threshold": calibration.REPORT_SPAN,
        "mean_v11_reward": round(mean(row["reward_v11"] for row in records), 6),
        "mean_counterfactual_v12_reward": round(mean(row["reward_v12"] for row in records), 6),
        "v11_no_signal_states": sum(row["v11_no_signal"] for row in per_state),
        "v12_no_signal_states": sum(row["v12_no_signal"] for row in per_state),
        "v11_material_signal_states": sum(row["v11_material_signal"] for row in per_state),
        "v12_material_signal_states": sum(row["v12_material_signal"] for row in per_state),
        "per_state": per_state,
    }


def analyze(client: Client, run_id: str) -> dict:
    run, mapping, items = require_complete_run(client, run_id)

    def read(item: object) -> dict:
        return audit_sample(client, item, mapping[item.task_id])

    with ThreadPoolExecutor(max_workers=8) as executor:
        records = list(executor.map(read, items))
    if not math.isclose(mean(row["reward_v11"] for row in records),
                        run.reward_mean, abs_tol=1e-5):
        raise RuntimeError(f"{run_id}: native mean differs from run aggregate")
    attach_replays(records, replay_valid_shots(records))
    return {
        "run_id": run_id,
        "url": PlatformLinks(ORG).evaluation(run_id),
        "temperature": run.options.temperature,
        "interpretation": "Same observed v11 actor shots and finished outcomes; only the reward formula changes. This does not measure a trained v12 model's skill.",
        **summarize(records, expected_tasks=calibration.TASKS,
                    repeats=calibration.REPEATS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True,
                        help="Completed decision-v11 calibration evaluation ID; repeatable")
    args = parser.parse_args()
    if len(set(args.run_id)) != len(args.run_id):
        raise ValueError("Duplicate calibration run ID")
    client = checked_client()
    reports = [analyze(client, run_id) for run_id in args.run_id]
    print(json.dumps(reports[0] if len(reports) == 1 else reports,
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
