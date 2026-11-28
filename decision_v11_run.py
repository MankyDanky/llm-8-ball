"""Fail-closed Trajectory launcher for the one-shot decision-v11 pilot.

``plan`` is entirely local. ``status`` only reads cloud state. The other
commands submit cloud work only when named explicitly. Run them in order:

    uv run python decision_v11_run.py plan
    uv run python decision_v11_run.py upload
    uv run python decision_v11_run.py diagnose
    uv run python decision_v11_run.py status
    uv run python decision_v11_run.py smoke
    uv run python decision_v11_run.py cost-gate
    uv run python decision_v11_run.py diagnose --all
    uv run python decision_v11_run.py baseline
    uv run python decision_v11_run.py train
    uv run python decision_v11_run.py checkpoint-eval --training-id trn_... --checkpoint-id cpt_...

The four-case diagnostic and four-task smoke are the calibration stage. The
remaining 26 diagnostics require clean native smoke grades and a live cost
gate. Training is capped at 20 steps and requires all 30 diagnostics and a
fully audited 75-task source-checkpoint baseline. Frozen deployment usage may
be billed separately from the managed actor evaluation.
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
from decision_v11.constants import (MAX_FOLLOWUP_SHOTS, SECRET_NAME,
                                    STEP49_DEPLOYMENT_ID)
from decision_v11.packaging import stage_runtime
from decision_v11.spec import (
    PILOT_TEST_COUNT,
    PILOT_TRAIN_COUNT,
    SPEC_NAME,
    build_spec,
    task_spec,
)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-decision-v11-state.json"
ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
SOURCE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
SOURCE_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
REWARD_COMPONENT = "decision_v11_frozen_continuation"
PILOT_STEP_CAP = 20
DIAGNOSTIC_CASES = tuple((split, index)
                         for split in ("train", "test") for index in range(15))
CALIBRATION_CASES = (("train", 14), ("test", 0),
                     ("test", 11), ("test", 13))
SMOKE_TASKS = 4
CEILING_USD = 1000.0
UNSETTLED_RESERVE_USD = 75.0
FUTURE_EVAL_RESERVE_USD = 100.0
RETAINED_MARGIN_USD = 150.0
TASK_COMMAND = re.compile(
    r"python -u -m decision_v11\.harness --task-id (\d+) --split test "
    r"--deployment-id (dpy_[A-Za-z0-9]+)"
)
INFERENCE = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 1280,
    "max_turns_per_trajectory": 2,
    "trajectory_timeout_seconds": 1800,
}
SMOKE_INFERENCE = {**INFERENCE, "val_num_tasks": SMOKE_TASKS}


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
                "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-decision-v11:" + key)),
            }
            _write_state(state)
        return key, records[key].copy()


def update(key: str, **fields: object) -> dict:
    with _locked_state():
        state = read_state()
        if key not in state["operations"]:
            raise KeyError(f"Unknown decision-v11 operation {key}")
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


def verify_deployment(client: Client, project: str) -> object:
    """Pin the frozen continuation to the playable source checkpoint."""
    deployment = client.deployments.retrieve(STEP49_DEPLOYMENT_ID)
    if (deployment.deployment_id != STEP49_DEPLOYMENT_ID or
            deployment.agent_id != project or
            deployment.checkpoint_id != SOURCE_CHECKPOINT_ID or
            deployment.base_model_slug != MODEL or
            deployment.role != "test" or deployment.status != "DEPLOYED" or
            not deployment.test_model_slug):
        raise RuntimeError("Frozen deployment differs from playable step-49 Qwen")
    return deployment


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def current_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-decision-v11-") as directory:
        return runtime_digest(stage_runtime(directory))


def spec_key(digest: str) -> str:
    return request_key({"name": SPEC_NAME, "runtime_digest": digest,
                        "train_count": PILOT_TRAIN_COUNT,
                        "test_count": PILOT_TEST_COUNT})


def uploaded_spec(client: Client, digest: str) -> str:
    bench_id = read_state()["specs"].get(spec_key(digest))
    if not bench_id:
        raise RuntimeError("Upload this exact decision-v11 runtime first")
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


def require_diagnostics(client: Client, digest: str, project: str,
                        cases: tuple[tuple[str, int], ...] = DIAGNOSTIC_CASES) -> None:
    records = read_state()["operations"]
    for split, task_id in cases:
        request = diagnostic_request(digest, project, split, task_id)
        record = records.get(request_key(request), {})
        diagnostic_id = record.get("diagnostic_id")
        if not diagnostic_id or not native_diagnostic(client, diagnostic_id):
            scenario = load_pilot_state(task_id, split)["scenario"]
            raise RuntimeError(
                f"Need clean native diagnostic for {split} {scenario} task {task_id}")


def evaluation_request(*, kind: str, project: str, bench_id: str,
                       checkpoint_id: str, training_id: str) -> dict:
    count = SMOKE_TASKS if kind == "smoke" else PILOT_TEST_COUNT
    return {"kind": kind, "project": project, "bench_id": bench_id,
            "model": MODEL, "training_id": training_id,
            "checkpoint_id": checkpoint_id, "split": "test",
            "task_count": count,
            "options": SMOKE_INFERENCE if kind == "smoke" else INFERENCE}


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
        if (match.group(2) != STEP49_DEPLOYMENT_ID or
                not item.env_vars or SECRET_NAME not in item.env_vars or
                index not in range(PILOT_TEST_COUNT) or
                item.split != "test" or
                item.label != f"decision-v11-test-{index:06d}" or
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
    usage = summary.get("frozen_usage")
    followup = summary.get("followup_shots")
    if (not isinstance(usage, dict) or type(followup) is not int or
            not 0 <= followup <= MAX_FOLLOWUP_SHOTS or
            type(usage.get("calls")) is not int or usage["calls"] != followup or
            type(usage.get("usage_reported_calls")) is not int or
            not 0 <= usage["usage_reported_calls"] <= followup or
            type(usage.get("prompt_tokens_when_reported")) is not int or
            type(usage.get("completion_tokens_when_reported")) is not int or
            usage["prompt_tokens_when_reported"] < 0 or
            usage["completion_tokens_when_reported"] < 0 or
            _number(usage.get("elapsed_seconds"), "frozen elapsed seconds") < 0 or
            summary.get("continuation_cap_reached") is not False):
        raise RuntimeError(f"{item.trajectory_id}: invalid frozen usage or cap audit")
    schema_valid = summary.get("schema_valid")
    if schema_valid is False:
        if (reward != 0 or summary.get("winner") != 1 - state["turn"] or
                followup != 0 or usage["calls"] != 0 or
                summary.get("continuation_outcome") != 0 or
                summary.get("continuation_ending") != "invalid_actor_shot" or
                summary.get("followup_invalid_action") is not None or
                summary.get("frozen_invalid_forfeits") != 0 or
                summary.get("first_event") is not None or
                summary.get("reward_details") != {"kind": "invalid_action"} or
                not isinstance(summary.get("invalid_action"), str) or
                not summary["invalid_action"]):
            raise RuntimeError(f"{item.trajectory_id}: inconsistent invalid action")
        return {"index": index, "reward": reward, "schema_valid": False,
                "winner": summary["winner"], "followup_shots": 0,
                "frozen_usage": usage, "frozen_invalid_forfeits": 0}
    if schema_valid is not True or summary.get("invalid_action") is not None:
        raise RuntimeError(f"{item.trajectory_id}: missing valid-shot status")
    winner = summary.get("winner")
    outcome = summary.get("continuation_outcome")
    if (winner not in (0, 1) or type(followup) is not int or
            not 0 <= followup <= MAX_FOLLOWUP_SHOTS or
            outcome != float(winner == state["turn"])):
        raise RuntimeError(f"{item.trajectory_id}: unfinished or corrupt continuation")
    ending = summary.get("continuation_ending")
    frozen_invalid = ending == "invalid_frozen_shot"
    if (ending not in {"first_shot_eight_ball", "eight_ball", "invalid_frozen_shot"} or
            (ending == "first_shot_eight_ball") != (followup == 0) or
            bool(summary.get("followup_invalid_action")) != frozen_invalid or
            summary.get("frozen_invalid_forfeits") != int(frozen_invalid)):
        raise RuntimeError(f"{item.trajectory_id}: invalid continuation ending")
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
            "winner": winner, "followup_shots": followup, "reward_kind": kind,
            "frozen_usage": usage, "frozen_invalid_forfeits": int(frozen_invalid)}


def audit_evaluation(client: Client, *, run_id: str, project: str,
                     bench_id: str, checkpoint_id: str,
                     expected_count: int = PILOT_TEST_COUNT) -> dict:
    """Fail closed on selection, identity, options, and every native grade."""
    if expected_count not in {SMOKE_TASKS, PILOT_TEST_COUNT}:
        raise ValueError("Unsupported decision evaluation cohort size")
    options = SMOKE_INFERENCE if expected_count == SMOKE_TASKS else INFERENCE
    run = client.evals.runs.retrieve(run_id)
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.reward_mean is None or run.total_rollouts != expected_count):
        raise RuntimeError(f"Evaluation {run_id} is incomplete or mismatched")
    selection = run.task_selection
    if (selection is None or selection.split != "test" or
            selection.selected_task_count != expected_count or
            selection.available_task_count != PILOT_TEST_COUNT):
        raise RuntimeError(f"Evaluation {run_id} selected the wrong test tasks")
    for field, requested in options.items():
        if getattr(run.options, field, None) != requested:
            raise RuntimeError(f"Evaluation {run_id} changed {field}")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != expected_count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != expected_count or
            any(getattr(live, field, None) != 0 for field in (
                "failed_rollouts", "cancelled_rollouts", "running_rollouts",
                "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError(f"Evaluation {run_id} lacks clean native grades")
    mapping = test_task_map(client, bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id, limit=100))
    if (len(rewards) != expected_count or
            not {item.task_id for item in rewards} <= set(mapping) or
            len({item.task_id for item in rewards}) != expected_count or
            len({item.trajectory_id for item in rewards}) != expected_count or
            (expected_count == PILOT_TEST_COUNT and
             {item.task_id for item in rewards} != set(mapping))):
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
            "frozen_invalid_forfeits": sum(row["frozen_invalid_forfeits"] for row in rows),
            "frozen_calls": sum(row["frozen_usage"]["calls"] for row in rows),
            "frozen_usage_reported_calls": sum(
                row["frozen_usage"]["usage_reported_calls"] for row in rows),
            "frozen_prompt_tokens_when_reported": sum(
                row["frozen_usage"]["prompt_tokens_when_reported"] for row in rows),
            "frozen_completion_tokens_when_reported": sum(
                row["frozen_usage"]["completion_tokens_when_reported"] for row in rows),
            "frozen_elapsed_seconds": round(sum(
                row["frozen_usage"]["elapsed_seconds"] for row in rows), 3),
            "by_scenario": {
                scenario: round(mean(row["reward"] for row in rows
                                     if load_pilot_state(row["index"], "test")["scenario"] == scenario), 6)
                for scenario in {load_pilot_state(row["index"], "test")["scenario"]
                                 for row in rows}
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


def require_smoke(client: Client, *, project: str, bench_id: str,
                  digest: str) -> dict:
    require_diagnostics(client, digest, project, CALIBRATION_CASES)
    request = evaluation_request(kind="smoke", project=project,
                                 bench_id=bench_id,
                                 checkpoint_id=SOURCE_CHECKPOINT_ID,
                                 training_id=SOURCE_TRAINING_ID)
    record = read_state()["operations"].get(request_key(request), {})
    if not record.get("run_id"):
        raise RuntimeError("Run the four-task step-49 smoke evaluation first")
    return audit_evaluation(client, run_id=record["run_id"], project=project,
                            bench_id=bench_id,
                            checkpoint_id=SOURCE_CHECKPOINT_ID,
                            expected_count=SMOKE_TASKS)


def posted_costs(client: Client) -> tuple[float, dict[str, float]]:
    """Read current posted run charges; Trajectory may post them later."""
    items, offset = [], 0
    while True:
        page = client.billing.list_run_costs(limit=50, offset=offset)
        items.extend(page.items)
        if len(items) >= page.total or not page.items:
            break
        offset += len(page.items)
    by_run = {item.run_id: _number(item.cents, "posted cents") / 100
              for item in items}
    return sum(by_run.values()), by_run


def cost_gate(client: Client, *, project: str, bench_id: str, digest: str,
              steps: int = PILOT_STEP_CAP, batch_size: int = 4,
              group_size: int = 8) -> dict:
    """Conservatively budget downstream work from audited live smoke usage.

    The frozen deployment's model calls may not appear in the evaluation's
    posted run charge, so their reported tokens are priced separately and
    added even if this double counts. Threefold scaling protects against the
    small smoke cohort and different train-position game lengths.
    """
    if not 1 <= steps <= PILOT_STEP_CAP or batch_size < 1 or group_size < 2:
        raise ValueError("Invalid cost-gate training plan")
    smoke = require_smoke(client, project=project, bench_id=bench_id,
                          digest=digest)
    posted_total, by_run = posted_costs(client)
    smoke_run_cost = by_run.get(smoke["run_id"])
    if smoke_run_cost is None or smoke_run_cost <= 0:
        raise RuntimeError("Four-task smoke run billing has not posted yet")
    calls = smoke["frozen_calls"]
    if (calls < SMOKE_TASKS or smoke["frozen_usage_reported_calls"] != calls or
            smoke["frozen_prompt_tokens_when_reported"] <= 0 or
            smoke["frozen_completion_tokens_when_reported"] <= 0):
        raise RuntimeError("Four-task smoke lacks complete frozen deployment usage")
    matches = [item for item in client.evals.list_models().items
               if item.base_model_slug == MODEL]
    if len(matches) != 1:
        raise RuntimeError("Frozen Qwen pricing is absent or ambiguous")
    pricing = matches[0].pricing
    prompt_price = _number(pricing.input, "frozen input USD per million")
    output_price = _number(pricing.output, "frozen output USD per million")
    if prompt_price < 0 or output_price < 0:
        raise RuntimeError("Frozen model pricing is invalid")
    frozen_smoke_estimate = (
        smoke["frozen_prompt_tokens_when_reported"] * prompt_price +
        smoke["frozen_completion_tokens_when_reported"] * output_price
    ) / 1_000_000
    remaining_diagnostics = len(DIAGNOSTIC_CASES) - len(CALIBRATION_CASES)
    validation_tasks = ((steps + 4) // 5) * PILOT_TEST_COUNT
    future_tasks = (remaining_diagnostics + PILOT_TEST_COUNT +
                    steps * batch_size * group_size + validation_tasks)
    projected = 3 * future_tasks * (smoke_run_cost + frozen_smoke_estimate) / SMOKE_TASKS
    reserve = (UNSETTLED_RESERVE_USD + FUTURE_EVAL_RESERVE_USD +
               RETAINED_MARGIN_USD)
    if posted_total + projected + reserve > CEILING_USD:
        raise RuntimeError(
            f"Cost gate failed: posted ${posted_total:.2f} + projected "
            f"${projected:.2f} + reserves ${reserve:.2f} exceeds "
            f"${CEILING_USD:.2f}")
    return {
        "smoke_run_id": smoke["run_id"],
        "smoke_posted_run_usd": round(smoke_run_cost, 4),
        "smoke_frozen_token_estimate_usd": round(frozen_smoke_estimate, 4),
        "frozen_calls": calls,
        "future_task_allowance": future_tasks,
        "projected_downstream_usd_3x": round(projected, 2),
        "posted_run_total_usd": round(posted_total, 2),
        "reserves_usd": reserve,
        "arithmetic_headroom_usd": round(CEILING_USD - posted_total - projected - reserve, 2),
        "note": ("Posted run charges may lag; frozen deployment usage is an "
                 "estimate from returned tokens and eval catalog rates, not "
                 "a verified wallet balance or hard provider spending limit"),
    }


def train_options(args: argparse.Namespace) -> dict:
    if not 1 <= args.steps <= PILOT_STEP_CAP:
        raise ValueError(f"Decision-v11 pilot is hard-capped at {PILOT_STEP_CAP} steps")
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
        "calibration_cases": [{"split": split, "task_id": index,
                               "scenario": load_pilot_state(index, split)["scenario"],
                               "actor_seat": load_pilot_state(index, split)["turn"]}
                              for split, index in CALIBRATION_CASES],
        "smoke_test_tasks": SMOKE_TASKS,
        "diagnostic_scenarios": scenarios,
        "runtime_sha256": current_digest(),
        "options": options,
        "estimated_train_sampled_rollouts": args.steps * args.batch_size * args.group_size,
        "cost_gate": {
            "requires_clean_four_case_diagnostics": True,
            "requires_clean_four_task_smoke": True,
            "requires_posted_smoke_billing_and_frozen_token_usage": True,
            "unsettled_charge_reserve_usd": UNSETTLED_RESERVE_USD,
            "future_evaluation_reserve_usd": FUTURE_EVAL_RESERVE_USD,
            "retained_margin_usd": RETAINED_MARGIN_USD,
            "arithmetic_credit_ceiling_usd": CEILING_USD,
        },
    }, indent=2, sort_keys=True))


def do_upload(client: Client, links: PlatformLinks, args: argparse.Namespace,
              project: str) -> None:
    with tempfile.TemporaryDirectory(prefix="pool-decision-v11-upload-") as directory:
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
    bench_id = uploaded_spec(client, digest)
    if args.all:
        gate = cost_gate(client, project=project, bench_id=bench_id,
                         digest=digest, steps=args.steps,
                         batch_size=args.batch_size, group_size=args.group_size)
        print("Live cost gate:", json.dumps(gate, sort_keys=True), flush=True)
        cases = tuple(case for case in DIAGNOSTIC_CASES
                      if case not in CALIBRATION_CASES)
    else:
        cases = CALIBRATION_CASES
    with tempfile.TemporaryDirectory(prefix="pool-decision-v11-diagnostic-") as directory:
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
                    print("Diagnostic concurrency limit reached; rerun diagnose "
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
        options=request["options"], parent_checkpoint_id=checkpoint_id,
        display_name=f"8-ball decision-v11 {kind} {request['task_count']} states",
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
    gate = cost_gate(client, project=project, bench_id=bench_id,
                     digest=digest, steps=args.steps,
                     batch_size=args.batch_size, group_size=args.group_size)
    print("Live cost gate:", json.dumps(gate, sort_keys=True), flush=True)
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
        display_name=f"8-ball decision-v11 one-shot pilot {args.steps} steps",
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
        raise RuntimeError("Candidate is not from the capped decision-v11 source run")
    return start_evaluation(client, links, kind="checkpoint-eval", project=project,
                            bench_id=bench_id, checkpoint_id=args.checkpoint_id,
                            training_id=args.training_id)


def do_status(client: Client, links: PlatformLinks, project: str) -> None:
    state = read_state()
    if not state["operations"]:
        print("No decision-v11 cloud operations recorded")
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
        elif kind in {"smoke", "baseline", "checkpoint-eval"} and entry.get("run_id"):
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
                    checkpoint_id=request["checkpoint_id"],
                    expected_count=request["task_count"]), sort_keys=True))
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
        "plan", "upload", "diagnose", "smoke", "cost-gate", "baseline", "train",
        "status", "checkpoint-eval"))
    result.add_argument("--all", action="store_true",
                        help="After smoke and cost gate, submit the remaining 26 diagnostics")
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
    verify_deployment(client, project)
    digest = current_digest()
    if args.command == "upload":
        do_upload(client, links, args, project)
    else:
        bench_id = uploaded_spec(client, digest)
        if args.command == "diagnose":
            do_diagnose(client, args, project, digest)
        elif args.command == "smoke":
            require_diagnostics(client, digest, project, CALIBRATION_CASES)
            source_checkpoint(client, project)
            start_evaluation(client, links, kind="smoke", project=project,
                             bench_id=bench_id, checkpoint_id=SOURCE_CHECKPOINT_ID,
                             training_id=SOURCE_TRAINING_ID)
        elif args.command == "cost-gate":
            print(json.dumps(cost_gate(
                client, project=project, bench_id=bench_id, digest=digest,
                steps=args.steps, batch_size=args.batch_size,
                group_size=args.group_size), indent=2, sort_keys=True))
        elif args.command == "baseline":
            require_diagnostics(client, digest, project)
            gate = cost_gate(client, project=project, bench_id=bench_id,
                             digest=digest, steps=args.steps,
                             batch_size=args.batch_size, group_size=args.group_size)
            print("Live cost gate:", json.dumps(gate, sort_keys=True), flush=True)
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
