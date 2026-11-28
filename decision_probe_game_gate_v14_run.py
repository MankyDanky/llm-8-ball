"""Offline plan and explicit cloud commands for the two-probe full-game gate.

`plan` is entirely local. No command runs on import. `diagnose`, `upload`, and
`submit-*` are separate cloud mutations and are never called by `plan`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push, start_task_diagnostic
from trajectory.lib.benchmarks import _BenchmarkPackage
from trajectory.lib.platform_links import PlatformLinks

from decision_probe_game_gate_v14.openings import (EXPECTED_SHA256,
                                                    audit_prior_openings,
                                                    identities, verify_openings)
from decision_probe_game_gate_v14.packaging import stage_runtime
from decision_probe_game_gate_v14.report import audit_case, summarize_pair
from decision_probe_game_gate_v14.spec import (GAME_COUNTS, INFERENCE,
                                                SPEC_NAMES, build_spec,
                                                task_spec)
from decision_probe_v2_train_run import (DEFAULT_CALIBRATION, PILOT_STEPS,
                                          audit_pilot_training,
                                          calibration_report)
from decision_v11.constants import SECRET_NAME, STEP49_DEPLOYMENT_ID
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              SOURCE_TRAINING_ID, checked_client,
                              posted_costs, project_id, runtime_digest,
                              source_checkpoint, verified_checkpoint,
                              verify_deployment)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-probe-game-gate-v14-state.json"
REPORTS = {stage: ROOT / f"decision_probe_game_gate_v14_{stage}_report.json"
           for stage in SPEC_NAMES}
TRAIN_STATE = ROOT / ".trajectory-decision-probe-v2-train-state.json"
FROZEN_SHA256 = "4e8d434c9a946a32821009a6e12f24c97d092b26d7f7719337ed6129c6d0a29a"
TASK_LABEL = re.compile(
    r"probe-game-v14-(dev|confirm)-(post|break)-seed-(\d{10})-actor-seat-([01])")
DIAGNOSTICS = (("post", identities("dev")[0][1], 0),
               ("post", identities("dev")[0][1], 1),
               ("break", next(seed for kind, seed in identities("dev")
                              if kind == "break"), 0),
               ("break", next(seed for kind, seed in identities("dev")
                              if kind == "break"), 1))
HISTORICAL_200_GAME_USD = 17.37907528
HISTORICAL_EVAL_IDS = ("evr_082271bc6c314fe5b2514f7d063398e5",
                       "evr_f21c9e275bdb42fb90af3ebe0820e2b7")
CEILING_USD = 1000.0
RESERVE_USD = 325.0
COST_MARGIN = 3.0
PROBE_GAME_MULTIPLIER = 2.0


def staged_digest() -> str:
    verify_openings()
    audit_prior_openings()
    with tempfile.TemporaryDirectory(prefix="pool-probe-game-v14-plan-") as directory:
        root = stage_runtime(directory)
        sample = _BenchmarkPackage(
            build_spec("dev").model_copy(
                update={"tasks": [task_spec("dev", *identities("dev")[0], 0)]}),
            root)
        files = [item.path for item in sample.files()]
        if any(path.endswith(".pyc") or "__pycache__" in path for path in files) or \
                ".dockerignore" not in files:
            raise RuntimeError("Packaged runtime contains ignored Python bytecode")
        expected = ["decision_probe_game_gate_v14/" + name for name in
                    ("harness.py", "openings.py", "spec.py", "post_break.jsonl",
                     "varied_break.jsonl")]
        if any(name not in files for name in expected):
            raise RuntimeError("Packaged runtime lacks a promotion gate source file")
        digest = runtime_digest(root)
        if FROZEN_SHA256 and digest != FROZEN_SHA256:
            raise RuntimeError(f"Promotion runtime changed: {digest}")
        return digest


def plan() -> dict:
    digest = staged_digest()
    return {
        "runtime_sha256": digest,
        "frozen_step49_checkpoint": SOURCE_CHECKPOINT_ID,
        "frozen_step49_deployment": STEP49_DEPLOYMENT_ID,
        "source_training_id": SOURCE_TRAINING_ID,
        "specs": {stage: {"name": SPEC_NAMES[stage],
                           "racks": len(identities(stage)),
                           "games_per_checkpoint": GAME_COUNTS[stage]}
                  for stage in SPEC_NAMES},
        "post_openings_sha256": EXPECTED_SHA256["post"],
        "break_openings_sha256": EXPECTED_SHA256["break"],
        "prior_ball_states_checked": audit_prior_openings(),
        "actor_inference_both_checkpoints": INFERENCE,
        "opponent": "pinned one-shot step49, temperature 0, 4096-token turn cap",
        "promotion_condition": "confirm paired bootstrap lower bound > 0, no cohort/seat regression or invalid-final increase",
        "cloud_resource_created": False,
    }


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


def key(digest: str, operation: str, checkpoint_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG}/probe-game-v14/{digest}/"
                                    f"{checkpoint_id}/{operation}"))


def candidate_identity(client: Client, saved: dict, project: str,
                       *, training_id: str, checkpoint_id: str) -> None:
    if not training_id or not checkpoint_id:
        raise RuntimeError("The pilot training ID and final checkpoint ID are required")
    training_state = json.loads(TRAIN_STATE.read_text()) if TRAIN_STATE.is_file() else {}
    if training_state.get("pilot_training_id") != training_id:
        raise RuntimeError("Candidate is outside the staged two-probe v2 pilot")
    run = client.rl.runs.retrieve(training_id)
    if (run.status != "succeeded" or run.agent_id != project or
            run.base_model_slug != MODEL or
            run.parent_checkpoint_id != SOURCE_CHECKPOINT_ID or
            run.bench_id != training_state.get("train_bench_id")):
        raise RuntimeError("Candidate pilot did not succeed from pinned step49")
    checkpoint = verified_checkpoint(
        client, project=project, training_id=training_id,
        checkpoint_id=checkpoint_id,
        expected_bench_id=training_state["train_bench_id"])
    if checkpoint.step_index != PILOT_STEPS:
        raise RuntimeError("Candidate is not the final five-step pilot weight")
    if saved.get("candidate_training_id") not in (None, training_id) or \
            saved.get("candidate_checkpoint_id") not in (None, checkpoint_id):
        raise RuntimeError("Promotion gate is already pinned to another candidate")
    if not saved.get("pilot_signal_passed"):
        pilot = audit_pilot_training(client, training_state["train_bench_id"],
                                     training_id, project=project)
        if not pilot["group_signal"]["passed"]:
            raise RuntimeError("Candidate pilot has no usable group reward signal")
        saved["pilot_signal_passed"] = True
    saved["candidate_training_id"] = training_id
    saved["candidate_checkpoint_id"] = checkpoint_id


def budget_gate(client: Client, saved: dict, *, stage: str) -> dict:
    if stage not in ("dev", "confirm"):
        raise ValueError("Budget stage must be dev or confirm")
    posted, by_id = posted_costs(client)
    pilot_id = saved.get("candidate_training_id")
    pilot_posted = by_id.get(pilot_id, 0.0) if pilot_id else None
    if pilot_id and pilot_posted <= 0:
        raise RuntimeError("Five-step pilot bill must be posted before full-game spend")
    historical_now = sum(by_id.get(run_id, 0.0) for run_id in HISTORICAL_EVAL_IDS)
    historical = max(HISTORICAL_200_GAME_USD, historical_now)
    calibration, _ = calibration_report(DEFAULT_CALIBRATION)
    deployment_total = calibration["summary"]["estimated_deployment_token_cost_usd"]
    if not isinstance(deployment_total, (int, float)) or \
            not math.isfinite(deployment_total) or deployment_total <= 0:
        raise RuntimeError("R8 frozen deployment token cost is unavailable")
    # R8's per-task deployment estimate covers two full games, so charging all
    # of it to one full-game here deliberately overprices opponent calls.
    deployment_per_game = deployment_total / 120
    managed_per_game = historical / 200 * PROBE_GAME_MULTIPLIER
    empirical_dev = None
    if stage == "confirm":
        records = saved.get("evals", {}).get("dev", {})
        if set(records) != {"baseline", "candidate"}:
            raise RuntimeError("Both development evaluations are required")
        costs = [by_id.get(records[arm], 0.0) for arm in ("baseline", "candidate")]
        if any(value <= 0 for value in costs):
            raise RuntimeError("Development evaluation bills must be posted before confirmation")
        empirical_dev = sum(costs) / (2 * GAME_COUNTS["dev"])
        managed_per_game = max(managed_per_game, empirical_dev)
    games = (len(DIAGNOSTICS) + 2 * GAME_COUNTS["dev"]
             if stage == "dev" else 2 * GAME_COUNTS["confirm"])
    projection = COST_MARGIN * (managed_per_game + deployment_per_game) * games
    result = {
        "stage": stage, "posted_organization_usd": round(posted, 2),
        "historical_200_game_reference_usd": round(historical, 4),
        "historical_eval_ids": list(HISTORICAL_EVAL_IDS),
        "same_protocol_games_stage_allowance": games,
        "five_step_pilot_posted_usd": round(pilot_posted, 4)
        if pilot_posted is not None else None,
        "per_game_floor_usd": round(historical / 200 * PROBE_GAME_MULTIPLIER, 6),
        "r8_deployment_tokens_usd_per_game_allowance":
            round(deployment_per_game, 6),
        "posted_dev_per_game_usd": round(empirical_dev, 6)
        if empirical_dev is not None else None,
        "projection_multiplier": COST_MARGIN,
        "projected_future_usd": round(projection, 2),
        "reserve_usd": RESERVE_USD, "credit_ceiling_usd": CEILING_USD,
        "unposted_costs_included": False,
        "passes": posted + projection + RESERVE_USD <= CEILING_USD,
    }
    if not result["passes"]:
        raise RuntimeError(f"Full-game gate budget failed: {json.dumps(result)}")
    return result


def verify_spec(client: Client, bench_id: str, stage: str) -> tuple[dict[str, tuple], str]:
    if client.specs.retrieve(bench_id).name != SPEC_NAMES[stage]:
        raise RuntimeError("Uploaded full-game spec name differs")
    if list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise RuntimeError("Full-game gate unexpectedly has train tasks")
    expected = {(kind, seed, seat) for kind, seed in identities(stage)
                for seat in (0, 1)}
    mapping = {}
    seen = set()
    runtimes = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        match = TASK_LABEL.fullmatch(item.label or "")
        if not match or match[1] != stage:
            raise RuntimeError("Unexpected full-game task label")
        identity = (match[2], int(match[3]), int(match[4]))
        expected_task = task_spec(stage, *identity)
        if (identity not in expected or identity in seen or
                item.split != "test" or not item.task_id or
                item.task_id in mapping or not item.runtime_id or
                item.run_command != expected_task.run_command or
                getattr(item.env_vars.get(SECRET_NAME), "secret_ref", None)
                != SECRET_NAME):
            raise RuntimeError("Uploaded full-game task differs from frozen manifest")
        mapping[item.task_id] = identity
        seen.add(identity)
        runtimes.add(item.runtime_id)
    if set(mapping.values()) != expected or len(tasks) != GAME_COUNTS[stage] or \
            len(runtimes) != 1:
        raise RuntimeError("Uploaded full-game task set is incomplete")
    runtime_id = next(iter(runtimes))
    matching = [row for row in client.specs.runtimes.list(bench_id)
                if row.runtime_id == runtime_id]
    if len(matching) != 1 or not matching[0].content_hash:
        raise RuntimeError("Uploaded full-game runtime has no content hash")
    return mapping, matching[0].content_hash


def require_spec(client: Client, saved: dict, stage: str) -> tuple[str, dict]:
    bench_id = saved.get("specs", {}).get(stage, {}).get("bench_id")
    if not bench_id or not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"Upload and ready the {stage} full-game spec first")
    mapping, remote_hash = verify_spec(client, bench_id, stage)
    expected_hash = saved["specs"][stage].get("cloud_runtime_content_hash")
    if not expected_hash or remote_hash != expected_hash:
        raise RuntimeError("Cloud full-game runtime differs from pinned content hash")
    hashes = {record.get("cloud_runtime_content_hash")
              for record in saved.get("specs", {}).values()
              if record.get("cloud_runtime_content_hash")}
    if len(hashes) != 1:
        raise RuntimeError("Development and confirmation use different cloud runtimes")
    return bench_id, mapping


def audit_eval(client: Client, *, saved: dict, stage: str, arm: str,
               project: str) -> dict:
    if arm not in ("baseline", "candidate"):
        raise ValueError("Unknown checkpoint arm")
    bench_id, mapping = require_spec(client, saved, stage)
    run_id = saved.get("evals", {}).get(stage, {}).get(arm)
    if not run_id:
        raise RuntimeError("No evaluation submitted for this stage and checkpoint")
    checkpoint = (SOURCE_CHECKPOINT_ID if arm == "baseline" else
                  saved["candidate_checkpoint_id"])
    training = (SOURCE_TRAINING_ID if arm == "baseline" else
                saved["candidate_training_id"])
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    count = GAME_COUNTS[stage]
    if (run.status != "completed" or run.agent_id != project or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint or
            run.training_run_id != training or run.deployment_id is not None or
            run.total_rollouts != count or selection is None or
            selection.split != "test" or
            selection.selected_task_count != count or
            selection.available_task_count != count or
            progress.total_rollouts != count or
            progress.terminal_rollouts != count or progress.remaining_rollouts != 0 or
            live is None or live.scored_rollouts != count or
            any(getattr(live, field, None) != 0 for field in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("Evaluation lacks every clean native full-game result")
    if run.options is None or any(getattr(run.options, name, None) != value
                                  for name, value in INFERENCE.items()):
        raise RuntimeError("Full-game actor inference differs between checkpoints")
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if (len(rewards) != count or
            {row.task_id for row in rewards} != set(mapping) or
            len({row.task_id for row in rewards}) != count or
            len({row.trajectory_id for row in rewards}) != count):
        raise RuntimeError("Native rewards omit or duplicate a paired game")
    rows = []
    for item in rewards:
        actor = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        components = actor.reward_components or []
        if len(components) != 1 or not components[0].explanation:
            raise RuntimeError("Native actor has no full-game explanation")
        explanation = json.loads(components[0].explanation)
        fixed_id = explanation.get("fixed_trajectory_id")
        if not fixed_id or fixed_id == item.trajectory_id:
            raise RuntimeError("Native frozen opponent trajectory is missing")
        fixed = client.trajectories.retrieve(fixed_id, include_steps=True)
        rows.append(audit_case(item, actor, fixed, stage=stage,
                               kind=mapping[item.task_id][0],
                               seed=mapping[item.task_id][1],
                               seat=mapping[item.task_id][2]))
    mean = sum(row["reward"] for row in rows) / count
    if run.reward_mean is None or not math.isfinite(run.reward_mean) or \
            abs(run.reward_mean - mean) > 1e-4:
        raise RuntimeError("Native evaluation mean differs from replayed wins")
    return {"run_id": run_id, "bench_id": bench_id,
            "checkpoint_id": checkpoint, "training_run_id": training,
            "native_games": count, "reward_mean": round(mean, 6),
            "rows": rows}


def report_stage(client: Client, saved: dict, stage: str, project: str) -> dict:
    baseline = audit_eval(client, saved=saved, stage=stage,
                          arm="baseline", project=project)
    candidate = audit_eval(client, saved=saved, stage=stage,
                           arm="candidate", project=project)
    paired = summarize_pair(stage, baseline["rows"], candidate["rows"])
    return {"stage": stage, "runtime_sha256": FROZEN_SHA256,
            "cloud_runtime_content_hash": saved["specs"][stage]["cloud_runtime_content_hash"],
            "baseline": baseline, "candidate": candidate, "paired": paired}


def _diagnostic_label(kind: str, seat: int) -> str:
    return f"{kind}-{seat}"


def require_diagnostics(client: Client, saved: dict) -> None:
    records = saved.get("diagnostics", {})
    if set(records) != {_diagnostic_label(kind, seat)
                       for kind, _, seat in DIAGNOSTICS}:
        raise RuntimeError("Four base-model container diagnostics are required")
    for kind, seed, seat in DIAGNOSTICS:
        did = records[_diagnostic_label(kind, seat)].get("id")
        if not did or client.diagnostics.get_status(did).status != "completed":
            raise RuntimeError("A full-game container diagnostic is unfinished")
        report = client.diagnostics.get_diagnostics(did)
        if report.failure or report.base_model_slug != MODEL or len(report.tasks or []) != 1:
            raise RuntimeError("A full-game diagnostic failed")
        result = report.tasks[0]
        if (result.status != "completed" or result.termination_reason != "ENV_DONE" or
                result.reward not in (0.0, 0.5, 1.0) or result.failure or
                not result.trajectory_id):
            raise RuntimeError("Full-game diagnostic lacks native grade")
        actor = client.trajectories.retrieve(result.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        explanation = json.loads(actor.reward_components[0].explanation)
        fixed = client.trajectories.retrieve(explanation["fixed_trajectory_id"],
                                              include_steps=True)
        audited = audit_case(result, actor, fixed, stage="dev", kind=kind,
                             seed=seed, seat=seat)
        if audited["shots"] <= 0:
            raise RuntimeError("Full-game diagnostic played no guarded physical shot")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "diagnose",
                                            "upload", "submit-dev", "report-dev",
                                            "submit-confirm", "report-confirm",
                                            "status"))
    parser.add_argument("--training-id")
    parser.add_argument("--checkpoint-id")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    digest = staged_digest()
    saved = load_state()
    if saved and saved.get("runtime_sha256") != digest:
        raise RuntimeError("Saved full-game gate belongs to another runtime")
    saved.setdefault("runtime_sha256", digest)
    client = checked_client()
    project = project_id(client)
    links = PlatformLinks.from_client(client)
    if args.command in ("diagnose", "upload", "submit-dev", "submit-confirm"):
        verify_deployment(client, project)
        source_checkpoint(client, project)
        candidate_identity(client, saved, project,
                           training_id=args.training_id or saved.get("candidate_training_id"),
                           checkpoint_id=args.checkpoint_id or saved.get("candidate_checkpoint_id"))
        save_state(saved)
    if args.command == "budget":
        print(json.dumps(budget_gate(client, saved, stage="confirm"
                                     if saved.get("dev_report_sha256") else "dev"), indent=2))
        return
    if args.command == "diagnose":
        print("Budget", json.dumps(budget_gate(client, saved, stage="dev")), flush=True)
        records = saved.setdefault("diagnostics", {})
        with tempfile.TemporaryDirectory(prefix="pool-probe-game-v14-diag-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != digest:
                raise RuntimeError("Diagnostic runtime changed after local plan")
            for kind, seed, seat in DIAGNOSTICS:
                label = _diagnostic_label(kind, seat)
                record = records.setdefault(label, {})
                if not record.get("id"):
                    if record.get("submitted"):
                        raise RuntimeError(f"Diagnostic {label} receipt is ambiguous")
                    record["submitted"] = True
                    save_state(saved)
                    receipt = start_task_diagnostic(
                        client, task_spec("dev", kind, seed, seat,
                                          with_runtime=True),
                        agent_id=project, root=root, base_model_slug=MODEL,
                        options={name: value for name, value in INFERENCE.items()
                                 if not name.startswith("val_")},
                    )
                    record["id"] = receipt.benchmark_diagnostic_id
                    save_state(saved)
                print("Diagnostic", label, record["id"], flush=True)
        return
    if args.command == "upload":
        require_diagnostics(client, saved)
        print("Budget", json.dumps(budget_gate(client, saved, stage="dev")), flush=True)
        with tempfile.TemporaryDirectory(prefix="pool-probe-game-v14-upload-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != digest:
                raise RuntimeError("Upload runtime changed after local plan")
            for stage in ("dev", "confirm"):
                record = saved.setdefault("specs", {}).setdefault(stage, {})
                if not record.get("bench_id"):
                    if record.get("operation_id"):
                        operation = get_operation(client, record["operation_id"])
                    else:
                        operation = start_push(
                            client, build_spec(stage), agent_id=project,
                            root=root, build_images=True,
                            idempotency_key=key(digest, f"upload/{stage}",
                                                saved["candidate_checkpoint_id"]))
                        record["operation_id"] = operation.id
                        save_state(saved)
                    result = operation.result(timeout=45 * 60)
                    record["bench_id"] = result.status.bench_id
                    save_state(saved)
                bench_id = record["bench_id"]
                if not client.specs.retrieve_readiness(bench_id).ready:
                    raise RuntimeError(f"Full-game {stage} spec is not ready")
                _, cloud_hash = verify_spec(client, bench_id, stage)
                if record.get("cloud_runtime_content_hash") not in (None, cloud_hash):
                    raise RuntimeError("Cloud runtime content hash changed")
                record["cloud_runtime_content_hash"] = cloud_hash
                save_state(saved)
                print("Spec", stage, bench_id, links.spec(project, bench_id))
            require_spec(client, saved, "dev")
            require_spec(client, saved, "confirm")
        return
    if args.command in ("submit-dev", "submit-confirm"):
        stage = "dev" if args.command == "submit-dev" else "confirm"
        require_diagnostics(client, saved)
        bench_id, _ = require_spec(client, saved, stage)
        if stage == "confirm":
            path = REPORTS["dev"]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != \
                    saved.get("dev_report_sha256"):
                raise RuntimeError("Audited development report changed or is missing")
            report = json.loads(path.read_text())
            if not report.get("paired", {}).get("development_screen", {}).get("passed"):
                raise RuntimeError("Candidate failed the development protocol screen")
        print("Budget", json.dumps(budget_gate(client, saved, stage="dev"
                                                if stage == "dev" else "confirm")),
              flush=True)
        records = saved.setdefault("evals", {}).setdefault(stage, {})
        for arm, checkpoint in (("baseline", SOURCE_CHECKPOINT_ID),
                                ("candidate", saved["candidate_checkpoint_id"])):
            if arm not in records:
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=checkpoint, task_split="test",
                    options=INFERENCE,
                    display_name=f"Two-probe full-game {stage} {arm} ({GAME_COUNTS[stage]} games)",
                    idempotency_key=key(digest, f"eval/{stage}/{arm}/{bench_id}",
                                        checkpoint))
                records[arm] = receipt.eval_run_id
                save_state(saved)
            print("Eval", stage, arm, records[arm],
                  links.evaluation(records[arm]), flush=True)
        return
    if args.command in ("report-dev", "report-confirm"):
        stage = "dev" if args.command == "report-dev" else "confirm"
        result = report_stage(client, saved, stage, project)
        path = REPORTS[stage]
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
        saved[f"{stage}_report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        save_state(saved)
        print(json.dumps({"report": str(path), "paired": result["paired"]}, indent=2))
        return
    print(json.dumps({"runtime_sha256": digest,
                      "candidate_training_id": saved.get("candidate_training_id"),
                      "candidate_checkpoint_id": saved.get("candidate_checkpoint_id"),
                      "diagnostics": saved.get("diagnostics", {}),
                      "specs": saved.get("specs", {}),
                      "evals": saved.get("evals", {}),
                      "dev_report_sha256": saved.get("dev_report_sha256"),
                      "confirm_report_sha256": saved.get("confirm_report_sha256")},
                     indent=2))


if __name__ == "__main__":
    main()
