"""Fail-closed Trajectory launcher for the one-shot decision-v10 pilot.

``plan`` is entirely local. ``status`` only reads cloud state. The other
commands submit cloud work only when named explicitly. Run them in order:

    uv run python decision_v10_run.py plan
    uv run python decision_v10_run.py upload
    uv run python decision_v10_run.py diagnose --all
    uv run python decision_v10_run.py status
    uv run python decision_v10_run.py baseline
    uv run python decision_v10_run.py train
    uv run python decision_v10_run.py checkpoint-eval --training-id trn_... --checkpoint-id cpt_...

Training is capped at 20 optimizer steps, starts a fresh optimizer from the
exact playable step-49 weights, and cannot begin until 30 stratum diagnostics
and the full 75-task same-spec baseline have native, audited grades.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, RateLimitError
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.dataset import load_pilot_state
from decision_v10.packaging import stage_runtime
from decision_v10.spec import (
    PILOT_TEST_COUNT,
    PILOT_TRAIN_COUNT,
    SPEC_NAME,
    build_spec,
    task_spec,
)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-decision-v10-state.json"
ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
SOURCE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
SOURCE_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
REWARD_COMPONENT = "decision_v10_fixed_continuation"
PILOT_STEP_CAP = 20
DIAGNOSTIC_CASES = tuple((split, index)
                         for split in ("train", "test") for index in range(15))
TASK_COMMAND = re.compile(
    r"python -u -m decision_v10\.harness --task-id (\d+) --split test"
)
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 1280,
    "max_turns_per_trajectory": 2,
    "trajectory_timeout_seconds": 1800,
}


def _empty_state() -> dict:
    return {"operations": {}, "specs": {}}


def read_state() -> dict:
    if not STATE.exists():
        return _empty_state()
    state = json.loads(STATE.read_text())
    if not isinstance(state, dict) or not isinstance(state.get("operations"), dict):
        raise RuntimeError(f"Invalid launcher state: {STATE}")
    state.setdefault("specs", {})
    return state


@contextmanager
def _locked_state():
    """Serialize local callers so the same request cannot race to submit."""
    lock_path = STATE.with_name(STATE.name + ".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def request_key(request: dict) -> str:
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def reserve(request: dict) -> tuple[str, dict]:
    key = request_key(request)
    with _locked_state():
        state = read_state()
        records = state["operations"]
        if key not in records:
            records[key] = {
                "request": request,
                "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-decision-v10:" + key)),
            }
            _write_state(state)
        return key, records[key].copy()


def update(key: str, **fields: object) -> dict:
    with _locked_state():
        state = read_state()
        if key not in state["operations"]:
            raise KeyError(f"Unknown decision-v10 operation {key}")
        state["operations"][key].update(fields)
        _write_state(state)
        return state["operations"][key].copy()


def claim_unkeyed_diagnostic(key: str) -> None:
    """Atomically claim a diagnostic before an API call with no key support."""
    with _locked_state():
        state = read_state()
        record = state["operations"][key]
        if record.get("diagnostic_id") or record.get("submitted"):
            raise RuntimeError("Diagnostic has already been submitted or is ambiguous")
        record["submitted"] = True
        _write_state(state)


def checked_client() -> Client:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}, got {organization}")
    return client


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT).items
               if item.name == PROJECT]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {PROJECT} project; got {len(matches)}")
    return matches[0].agent_id


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def current_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-decision-v10-") as directory:
        return runtime_digest(stage_runtime(directory))


def spec_key(digest: str) -> str:
    return request_key({"name": SPEC_NAME, "runtime_digest": digest,
                        "train_count": PILOT_TRAIN_COUNT,
                        "test_count": PILOT_TEST_COUNT})


def uploaded_spec(client: Client, digest: str) -> str:
    bench_id = read_state()["specs"].get(spec_key(digest))
    if not bench_id:
        raise RuntimeError("Upload this exact decision-v10 runtime first")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Spec {bench_id} is not ready")
    if client.specs.retrieve(bench_id).name != SPEC_NAME:
        raise RuntimeError(f"Spec {bench_id} has the wrong name")
    return bench_id


def verified_checkpoint(client: Client, *, project: str, training_id: str,
                        checkpoint_id: str, expected_bench_id: str | None = None):
    run = client.rl.runs.retrieve(training_id)
    if (run.agent_id != project or run.base_model_slug != MODEL or
            run.status not in {"running", "succeeded", "cancelled"} or
            (expected_bench_id is not None and run.bench_id != expected_bench_id)):
        raise RuntimeError(f"Checkpoint source run {training_id} has the wrong identity")
    checkpoint = next((item for item in client.rl.checkpoints.list(training_id)
                       if item.checkpoint_id == checkpoint_id), None)
    if (checkpoint is None or checkpoint.training_run_id != training_id or
            checkpoint.base_model_slug != MODEL or not checkpoint.is_deployable):
        raise RuntimeError(f"Checkpoint {checkpoint_id} is not committed in {training_id}")
    return checkpoint


def source_checkpoint(client: Client, project: str):
    return verified_checkpoint(client, project=project,
                               training_id=SOURCE_TRAINING_ID,
                               checkpoint_id=SOURCE_CHECKPOINT_ID)


def diagnostic_request(digest: str, project: str, split: str, task_id: int) -> dict:
    return {"kind": "diagnose", "spec_key": spec_key(digest), "project": project,
            "model": MODEL, "split": split, "task_id": task_id,
            "options": INFERENCE}


def native_diagnostic(client: Client, diagnostic_id: str) -> bool:
    status = client.diagnostics.get_status(diagnostic_id)
    if status.status != "completed":
        return False
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    return (not report.failure and len(report.tasks or []) == 1 and
            report.tasks[0].status == "completed" and
            report.tasks[0].termination_reason == "ENV_DONE" and
            report.tasks[0].reward is not None)


def require_diagnostics(client: Client, digest: str, project: str) -> None:
    records = read_state()["operations"]
    for split, task_id in DIAGNOSTIC_CASES:
        request = diagnostic_request(digest, project, split, task_id)
        record = records.get(request_key(request), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id or not native_diagnostic(client, diagnostic_id):
            scenario = load_pilot_state(task_id, split)["scenario"]
            raise RuntimeError(
                f"Need clean native diagnostic for {split} {scenario} task {task_id}")


def evaluation_request(*, kind: str, project: str, bench_id: str,
                       checkpoint_id: str, training_id: str) -> dict:
    return {"kind": kind, "project": project, "bench_id": bench_id,
            "model": MODEL, "training_id": training_id,
            "checkpoint_id": checkpoint_id, "split": "test",
            "task_count": PILOT_TEST_COUNT, "options": INFERENCE}


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RuntimeError(f"Invalid {label}: {value!r}")
    return float(value)


def _close(left: object, right: object, label: str, *, tolerance: float = 1e-6) -> None:
    if abs(_number(left, label) - _number(right, label)) > tolerance:
        raise RuntimeError(f"{label} differs: {left!r} versus {right!r}")


def test_task_map(client: Client, bench_id: str) -> dict[str, int]:
    """Require all and only the 75 named development tasks in one runtime."""
    if client.specs.retrieve(bench_id).name != SPEC_NAME:
        raise RuntimeError("The remote spec name differs from the frozen pilot")
    result: dict[str, int] = {}
    runtimes: set[str] = set()
    for item in client.specs.tasks.list(bench_id, split="test", limit=100):
        match = TASK_COMMAND.fullmatch(item.run_command or "")
        if match is None:
            raise RuntimeError(f"Unexpected test command for {item.task_id}")
        index = int(match.group(1))
        if (index not in range(PILOT_TEST_COUNT) or
                item.split != "test" or
                item.label != f"decision-v10-test-{index:06d}" or
                not item.task_id or item.task_id in result or not item.runtime_id):
            raise RuntimeError(f"Mismatched or duplicate test task {item.task_id}")
        result[item.task_id] = index
        runtimes.add(item.runtime_id)
    if (len(result) != PILOT_TEST_COUNT or
            set(result.values()) != set(range(PILOT_TEST_COUNT)) or len(runtimes) != 1):
        raise RuntimeError("Remote development manifest is incomplete or mixed-runtime")
    return result


def _audit_reward(client: Client, item, index: int) -> dict:
    trajectory = client.trajectories.retrieve(
        item.trajectory_id, include_reward_components=True)
    if (trajectory.status != "completed" or
            trajectory.termination_reason != "ENV_DONE" or
            trajectory.task_id not in (None, item.task_id)):
        raise RuntimeError(f"{item.trajectory_id}: missing native ENV_DONE grade")
    reward = _number(item.reward, "native reward")
    if not 0 <= reward <= 1:
        raise RuntimeError(f"{item.trajectory_id}: reward outside [0,1]")
    _close(trajectory.reward, reward, "trajectory reward")
    components = trajectory.reward_components or []
    if len(components) != 1 or components[0].name != REWARD_COMPONENT:
        raise RuntimeError(f"{item.trajectory_id}: wrong reward component")
    component = components[0]
    _close(component.value, reward, "component reward")
    _close(component.weight, 1, "component weight")
    if component.scaled_value is not None:
        _close(component.scaled_value, reward, "scaled reward")
    try:
        summary = json.loads(component.explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{item.trajectory_id}: invalid reward explanation") from exc
    state = load_pilot_state(index, "test")
    if (summary.get("task_id") != index or summary.get("split") != "test" or
            summary.get("scenario") != state["scenario"] or
            summary.get("state_sha256") != state["state_sha256"] or
            summary.get("actor_seat") != state["turn"] or
            summary.get("termination_reason") != "ENV_DONE"):
        raise RuntimeError(f"{item.trajectory_id}: mismatched task identity")
    _close(summary.get("reward"), reward, "summary reward")
    schema_valid = summary.get("schema_valid")
    if schema_valid is False:
        if (reward != 0 or summary.get("winner") != 1 - state["turn"] or
                summary.get("followup_shots") != 0 or
                summary.get("continuation_outcome") != 0 or
                summary.get("first_event") is not None or
                summary.get("reward_details") != {"kind": "invalid_action"} or
                not isinstance(summary.get("invalid_action"), str) or
                not summary["invalid_action"]):
            raise RuntimeError(f"{item.trajectory_id}: inconsistent invalid action")
        return {"index": index, "reward": reward, "schema_valid": False,
                "winner": summary["winner"], "followup_shots": 0}
    if schema_valid is not True or summary.get("invalid_action") is not None:
        raise RuntimeError(f"{item.trajectory_id}: missing valid-shot status")
    winner = summary.get("winner")
    followup = summary.get("followup_shots")
    outcome = summary.get("continuation_outcome")
    if (winner not in (0, 1) or type(followup) is not int or
            not 0 <= followup <= 40 or outcome != float(winner == state["turn"])):
        raise RuntimeError(f"{item.trajectory_id}: unfinished or corrupt continuation")
    event = summary.get("first_event")
    details = summary.get("reward_details")
    if not isinstance(event, dict) or not isinstance(details, dict):
        raise RuntimeError(f"{item.trajectory_id}: missing first-shot audit")
    kind = details.get("kind")
    quality = details.get("immediate_quality")
    if event.get("foul"):
        if kind != "foul" or quality != 0 or reward != 0:
            raise RuntimeError(f"{item.trajectory_id}: foul score differs")
    else:
        if state["phase"] == "break":
            expected_quality = 0.5 if set(event.get("pocketed", [])) - {"cue"} else 0.2
            expected_kind = "legal_break"
        elif event.get("called_pot"):
            expected_quality, expected_kind = 1.0, "legal_called_pot"
        elif kind == "legal_safety":
            expected_quality, expected_kind = 0.25, "legal_safety"
        else:
            expected_quality, expected_kind = 0.1, "missed_call"
        if kind != expected_kind:
            raise RuntimeError(f"{item.trajectory_id}: first-shot kind differs")
        _close(quality, expected_quality, "immediate quality")
        _close(reward, round(0.9 * outcome + 0.1 * expected_quality, 6),
               "decision reward")
    _close(details.get("continuation_outcome"), outcome, "reward outcome")
    return {"index": index, "reward": reward, "schema_valid": True,
            "winner": winner, "followup_shots": followup, "reward_kind": kind}


def audit_evaluation(client: Client, *, run_id: str, project: str,
                     bench_id: str, checkpoint_id: str) -> dict:
    """Fail closed on selection, identity, options, all 75 native trajectories."""
    run = client.evals.runs.retrieve(run_id)
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.reward_mean is None or run.total_rollouts != PILOT_TEST_COUNT):
        raise RuntimeError(f"Evaluation {run_id} is incomplete or mismatched")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != PILOT_TEST_COUNT or
            selection.available_task_count != PILOT_TEST_COUNT):
        raise RuntimeError(f"Evaluation {run_id} did not select all 75 test tasks")
    for field, requested in INFERENCE.items():
        if getattr(run.options, field, None) != requested:
            raise RuntimeError(f"Evaluation {run_id} changed {field}")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != PILOT_TEST_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != PILOT_TEST_COUNT or
            any(getattr(live, field, None) != 0 for field in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError(f"Evaluation {run_id} lacks 75 clean native grades")
    mapping = test_task_map(client, bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != PILOT_TEST_COUNT or
            {item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != PILOT_TEST_COUNT):
        raise RuntimeError(f"Evaluation {run_id} has missing or duplicate task rewards")
    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(
            lambda item: _audit_reward(client, item, mapping[item.task_id]), rewards))
    _close(run.reward_mean, mean(row["reward"] for row in rows),
           "evaluation reward mean", tolerance=1e-5)
    return {"run_id": run_id, "count": len(rows),
            "reward_mean": mean(row["reward"] for row in rows),
            "invalid_actions": sum(not row["schema_valid"] for row in rows),
            "mean_followup_shots": mean(row["followup_shots"] for row in rows),
            "by_scenario": {
                scenario: round(mean(row["reward"] for row in rows
                                     if load_pilot_state(row["index"], "test")["scenario"] == scenario), 6)
                for scenario in {load_pilot_state(index, "test")["scenario"] for index in range(15)}
            }}


def require_baseline(client: Client, *, project: str, bench_id: str) -> dict:
    request = evaluation_request(kind="baseline", project=project,
                                 bench_id=bench_id,
                                 checkpoint_id=SOURCE_CHECKPOINT_ID,
                                 training_id=SOURCE_TRAINING_ID)
    record = read_state()["operations"].get(request_key(request), {})
    if not record.get("run_id"):
        raise RuntimeError("Run the exact 75-task source-checkpoint baseline first")
    return audit_evaluation(client, run_id=record["run_id"], project=project,
                            bench_id=bench_id,
                            checkpoint_id=SOURCE_CHECKPOINT_ID)


def train_options(args: argparse.Namespace) -> dict:
    if not 1 <= args.steps <= PILOT_STEP_CAP:
        raise ValueError(f"Decision-v10 pilot is hard-capped at {PILOT_STEP_CAP} steps")
    if args.batch_size < 1 or args.group_size < 2 or \
            args.max_concurrent <= args.batch_size * args.group_size:
        raise ValueError("Need batch >=1, group >=2, concurrency > batch × group")
    if not 1e-8 <= args.learning_rate <= 1e-2:
        raise ValueError("Learning rate is outside Trajectory's supported range")
    return {
        **INFERENCE,
        "temperature": 1.0,
        "algorithm": "gspo",
        "num_steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "max_concurrent_trajectories": args.max_concurrent,
        "learning_rate": args.learning_rate,
        "lr_warmup_steps": 3,
        "lr_hold_steps": 12,
        "lr_min_ratio": 0.1,
        "val_interval_steps": 5,
        "val_num_tasks": PILOT_TEST_COUNT,
        "val_reasoning_effort": INFERENCE["reasoning_effort"],
        "val_temperature": INFERENCE["temperature"],
        "val_max_output_tokens_per_turn": INFERENCE["max_output_tokens_per_turn"],
        "val_max_output_tokens_per_trajectory": INFERENCE["max_output_tokens_per_trajectory"],
        "val_max_turns_per_trajectory": INFERENCE["max_turns_per_trajectory"],
        "val_trajectory_timeout_seconds": INFERENCE["trajectory_timeout_seconds"],
        "load_weights_only": True,
    }


def do_plan(args: argparse.Namespace) -> None:
    options = train_options(args)
    manifest = build_spec()
    scenarios = {split: [load_pilot_state(index, split)["scenario"] for index in range(15)]
                 for split in ("train", "test")}
    if len(manifest.tasks) != PILOT_TRAIN_COUNT + PILOT_TEST_COUNT:
        raise RuntimeError("Pilot manifest has the wrong size")
    print(json.dumps({
        "spec": SPEC_NAME,
        "organization": ORG,
        "project": PROJECT,
        "model": MODEL,
        "source_training_id": SOURCE_TRAINING_ID,
        "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
        "train_tasks": PILOT_TRAIN_COUNT,
        "test_tasks": PILOT_TEST_COUNT,
        "diagnostic_cases": len(DIAGNOSTIC_CASES),
        "diagnostic_scenarios": scenarios,
        "runtime_sha256": current_digest(),
        "options": options,
        "estimated_train_sampled_rollouts": args.steps * args.batch_size * args.group_size,
        "cost_plan_usd": {
            "last_posted_total": 468.9025,
            "last_posted_total_note": "2026-11-26 13:03 UTC; may lag",
            "historical_long_game_per_step": 0.924,
            "pilot_training_allowance": round(args.steps * 1.4, 2),
            "diagnostics_baseline_checkpoint_eval_allowance": 7.0,
            "pilot_total_allowance": round(args.steps * 1.4 + 7, 2),
            "unsettled_charge_reserve": 75.0,
            "future_evaluation_reserve": 100.0,
            "retained_margin": 150.0,
            "arithmetic_remainder_after_allowance_and_reserves": round(
                1000 - 468.9025 - (args.steps * 1.4 + 7) - 75 - 100 - 150, 2),
            "note": "Planning allowance, not an enforced dollar cap or live wallet balance",
        },
    }, indent=2, sort_keys=True))


def do_upload(client: Client, links: PlatformLinks, args: argparse.Namespace,
              project: str) -> None:
    with tempfile.TemporaryDirectory(prefix="pool-decision-v10-upload-") as directory:
        root = stage_runtime(directory)
        digest = runtime_digest(root)
        key, record = reserve({"kind": "upload", "project": project,
                               "spec_key": spec_key(digest), "name": SPEC_NAME})
        bench_id = record.get("bench_id")
        if not bench_id:
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                operation = start_push(
                    client, build_spec(), agent_id=project, root=root,
                    build_images=True, idempotency_key=record["idempotency_key"])
                update(key, operation_id=operation.id)
                print("Upload operation:", operation.id, flush=True)
            try:
                result = operation.result(timeout=args.wait_seconds)
            except TimeoutError:
                print("Upload still running; rerun upload or status to reconnect", flush=True)
                return
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError("Upload ended without a benchmark ID")
            update(key, bench_id=bench_id)
        with _locked_state():
            state = read_state()
            state["specs"][spec_key(digest)] = bench_id
            _write_state(state)
    uploaded_spec(client, digest)
    print("Ready spec:", bench_id, links.spec(project, bench_id), flush=True)


def do_diagnose(client: Client, args: argparse.Namespace, project: str,
                digest: str) -> None:
    uploaded_spec(client, digest)
    cases = DIAGNOSTIC_CASES if args.all else ((args.split, args.task_id),)
    if any(task_id not in range(15) for _, task_id in cases):
        raise ValueError("Pilot diagnostics use one representative ID per stratum, 0..14")
    with tempfile.TemporaryDirectory(prefix="pool-decision-v10-diagnostic-") as directory:
        root = stage_runtime(directory)
        if runtime_digest(root) != digest:
            raise RuntimeError("Runtime changed while staging diagnostics")
        for split, task_id in cases:
            request = diagnostic_request(digest, project, split, task_id)
            key, record = reserve(request)
            if record.get("diagnostic_id"):
                print("Existing diagnostic:", split, task_id,
                      record["diagnostic_id"], flush=True)
                continue
            if record.get("submitted"):
                raise RuntimeError(
                    f"Diagnostic {split}:{task_id} has an ambiguous receipt; reconcile before retry")
            task = task_spec(task_id, split, with_runtime=True)
            # The SDK diagnostic endpoint has no idempotency key. Mark before
            # submit and never replay an ambiguous receipt. A definite 429 may
            # be retried after the organization concurrency slot clears.
            claim_unkeyed_diagnostic(key)
            try:
                receipt = start_task_diagnostic(
                    client, task, agent_id=project, root=root,
                    base_model_slug=MODEL, options=INFERENCE)
            except RateLimitError as exc:
                if "concurrency_limit_exceeded" in str(exc):
                    update(key, submitted=False, last_error="concurrency_limit_exceeded")
                    print("Diagnostic concurrency limit reached; rerun diagnose --all "
                          "after current cases finish", flush=True)
                    return
                raise
            update(key, diagnostic_id=receipt.benchmark_diagnostic_id)
            print("Diagnostic submitted:", split, task_id,
                  load_pilot_state(task_id, split)["scenario"],
                  receipt.benchmark_diagnostic_id, flush=True)


def start_evaluation(client: Client, links: PlatformLinks, *, kind: str,
                     project: str, bench_id: str, checkpoint_id: str,
                     training_id: str) -> str:
    request = evaluation_request(kind=kind, project=project, bench_id=bench_id,
                                 checkpoint_id=checkpoint_id,
                                 training_id=training_id)
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing evaluation:", record["run_id"],
              links.evaluation(record["run_id"]), flush=True)
        return record["run_id"]
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=MODEL, task_split="test",
        options=INFERENCE, parent_checkpoint_id=checkpoint_id,
        display_name=f"8-ball decision-v10 {kind} 75 states",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.eval_run_id)
    print("Evaluation:", receipt.eval_run_id,
          links.evaluation(receipt.eval_run_id), flush=True)
    return receipt.eval_run_id


def do_train(client: Client, links: PlatformLinks, args: argparse.Namespace,
             *, project: str, bench_id: str, digest: str) -> str:
    options = train_options(args)
    source_checkpoint(client, project)
    require_diagnostics(client, digest, project)
    baseline = require_baseline(client, project=project, bench_id=bench_id)
    request = {"kind": "train", "project": project, "bench_id": bench_id,
               "model": MODEL, "source_training_id": SOURCE_TRAINING_ID,
               "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
               "baseline_id": baseline["run_id"], "options": options}
    key, record = reserve(request)
    if record.get("run_id"):
        print("Existing training:", record["run_id"],
              links.training(record["run_id"]), flush=True)
        return record["run_id"]
    receipt = client.rl.train(
        bench_id=bench_id, base_model_slug=MODEL,
        parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
        options=options,
        display_name=f"8-ball decision-v10 one-shot pilot {args.steps} steps",
        idempotency_key=record["idempotency_key"],
    )
    update(key, run_id=receipt.training_run_id)
    print("Training:", receipt.training_run_id,
          links.training(receipt.training_run_id), flush=True)
    return receipt.training_run_id


def do_checkpoint_eval(client: Client, links: PlatformLinks, args: argparse.Namespace,
                       *, project: str, bench_id: str) -> str:
    if not args.training_id or not args.checkpoint_id:
        raise ValueError("checkpoint-eval needs --training-id and --checkpoint-id")
    verified_checkpoint(client, project=project, training_id=args.training_id,
                        checkpoint_id=args.checkpoint_id,
                        expected_bench_id=bench_id)
    run = client.rl.runs.retrieve(args.training_id)
    if (run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            not 1 <= run.options.num_steps <= PILOT_STEP_CAP or
            run.options.load_weights_only is not True):
        raise RuntimeError("Candidate is not from the capped decision-v10 source run")
    return start_evaluation(client, links, kind="checkpoint-eval", project=project,
                            bench_id=bench_id, checkpoint_id=args.checkpoint_id,
                            training_id=args.training_id)


def do_status(client: Client, links: PlatformLinks, project: str) -> None:
    state = read_state()
    if not state["operations"]:
        print("No decision-v10 cloud operations recorded")
        return
    for entry in state["operations"].values():
        request = entry["request"]
        kind = request["kind"]
        if kind == "upload":
            bench = entry.get("bench_id")
            if bench:
                print("Upload", bench, "ready", client.specs.retrieve_readiness(bench).ready,
                      links.spec(project, bench))
            else:
                print("Upload", entry.get("operation_id", "receipt pending"))
        elif kind == "diagnose":
            diagnostic = entry.get("diagnostic_id")
            status = (client.diagnostics.get_status(diagnostic).status
                      if diagnostic else "receipt pending")
            print("Diagnostic", request["split"], request["task_id"],
                  diagnostic, status,
                  "native", native_diagnostic(client, diagnostic)
                  if diagnostic and status == "completed" else None)
        elif kind in {"baseline", "checkpoint-eval"} and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print(kind, run_id, run.status, "scored",
                  live.scored_rollouts if live else None, "failed",
                  live.failed_rollouts if live else None,
                  links.evaluation(run_id))
            if run.status == "completed":
                print("Native audit:", json.dumps(audit_evaluation(
                    client, run_id=run_id, project=project,
                    bench_id=request["bench_id"],
                    checkpoint_id=request["checkpoint_id"]), sort_keys=True))
        elif kind == "train" and entry.get("run_id"):
            run_id = entry["run_id"]
            run = client.rl.runs.retrieve(run_id)
            progress = client.rl.runs.progress(run_id)
            print("Training", run_id, run.status,
                  f"{progress.completed_steps}/{progress.total_steps} steps",
                  links.training(run_id), "failure", run.failure)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=(
        "plan", "upload", "diagnose", "baseline", "train",
        "status", "checkpoint-eval"))
    result.add_argument("--split", choices=("train", "test"), default="train")
    result.add_argument("--task-id", type=int, default=0)
    result.add_argument("--all", action="store_true",
                        help="Submit all 30 train/test stratum diagnostics, resumably")
    result.add_argument("--steps", type=int, default=PILOT_STEP_CAP)
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--group-size", type=int, default=8)
    result.add_argument("--max-concurrent", type=int, default=40)
    result.add_argument("--learning-rate", type=float, default=1e-5)
    result.add_argument("--wait-seconds", type=int, default=45)
    result.add_argument("--training-id")
    result.add_argument("--checkpoint-id")
    return result


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if not 1 <= args.wait_seconds <= 60:
        raise ValueError("--wait-seconds must be 1..60")
    if args.command == "plan":
        do_plan(args)
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    project = project_id(client)
    if args.command == "status":
        do_status(client, links, project)
        return
    digest = current_digest()
    if args.command == "upload":
        do_upload(client, links, args, project)
    else:
        bench_id = uploaded_spec(client, digest)
        if args.command == "diagnose":
            do_diagnose(client, args, project, digest)
        elif args.command == "baseline":
            source_checkpoint(client, project)
            start_evaluation(client, links, kind="baseline", project=project,
                             bench_id=bench_id, checkpoint_id=SOURCE_CHECKPOINT_ID,
                             training_id=SOURCE_TRAINING_ID)
        elif args.command == "train":
            do_train(client, links, args, project=project,
                     bench_id=bench_id, digest=digest)
        elif args.command == "checkpoint-eval":
            do_checkpoint_eval(client, links, args, project=project,
                               bench_id=bench_id)


if __name__ == "__main__":
    main()
