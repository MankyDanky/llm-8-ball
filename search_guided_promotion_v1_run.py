"""Offline-first, cost-gated launcher for the search24 full-game promotion gate.

Only explicit ``diagnose``, ``upload``, and ``submit`` commands create cloud
resources. ``plan`` is local. No cloud command is called on import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11.constants import STEP49_DEPLOYMENT_ID
from decision_v11_run import (checked_client, posted_costs, project_id,
                              runtime_digest, source_checkpoint,
                              verified_checkpoint, verify_deployment)
from search_guided_pilot_v1.audit import (PILOT_STEPS, audit_eval as audit_pilot_eval,
                                          audit_training as audit_pilot_training,
                                          paired_checkpoint_gate)
from search_guided_promotion_v1.openings import (FILE_SHA256, audit_prior_openings,
                                                 game_identities, identities)
from search_guided_promotion_v1.packaging import stage_runtime
from search_guided_promotion_v1.report import (BASELINE_CHECKPOINT_ID,
                                               BASELINE_TRAINING_ID, MODEL, ORG,
                                               PROJECT_ID, audit_case,
                                               compare_runs, read_run, task_map)
from search_guided_promotion_v1.spec import (GAME_COUNTS, INFERENCE,
                                             SPEC_NAMES, build_spec, task_spec)
from search_guided_v1_pilot import (STATE as PILOT_STATE,
                                    in_flight_runs)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-search-guided-promotion-v1-state.json"
CALIBRATION_EVAL_ID = "evr_a39d358f39964005bb8c73d4c0692974"
REPORTS = {stage: ROOT / f"search_guided_promotion_v1_{stage}_report.json"
           for stage in SPEC_NAMES}
FROZEN_RUNTIME_SHA256 = "21965abbf6156f49da28f07d2a5a0e0c2d60864e86910787221f23af5e57e66e"
CEILING_USD = 1000.0
RESERVE_USD = 325.0
DEV_ALLOWANCE_USD = 20.0
HISTORICAL_QWEN_GAME_FLOOR_USD = 0.0065
COST_MARGIN = 3.0
DIAGNOSTICS = (
    ("post", identities("dev")[0][1], "search24", 0),
    ("post", identities("dev")[0][1], "step49", 1),
    ("break", next(seed for kind, seed in identities("dev") if kind == "break"),
     "search24", 1),
    ("break", next(seed for kind, seed in identities("dev") if kind == "break"),
     "step49", 0),
)


def read_state() -> dict:
    if not STATE.is_file():
        return {}
    value = json.loads(STATE.read_text())
    if not isinstance(value, dict):
        raise RuntimeError("Malformed promotion gate state")
    return value


def write_state(value: dict) -> None:
    temp = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temp, STATE)


def key(saved: dict, operation: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/search-guided-promotion-v1/"
                     f"{saved['runtime_sha256']}/"
                     f"{saved['candidate_checkpoint_id']}/{operation}"))


def current_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-search-promotion-plan-") as directory:
        digest = runtime_digest(stage_runtime(directory))
    if digest != FROZEN_RUNTIME_SHA256:
        raise RuntimeError(f"Promotion runtime drifted: {digest}")
    return digest


def plan() -> dict:
    digest = current_digest()
    return {
        "organization": ORG, "project_id": PROJECT_ID,
        "model": MODEL, "runtime_sha256": digest,
        "frozen_step49_checkpoint_id": BASELINE_CHECKPOINT_ID,
        "frozen_step49_deployment_id": STEP49_DEPLOYMENT_ID,
        "specs": {stage: {"name": SPEC_NAMES[stage],
                           "racks": len(identities(stage)),
                           "games_per_checkpoint": GAME_COUNTS[stage],
                           "games_for_checkpoint_pair": 2 * GAME_COUNTS[stage]}
                  for stage in SPEC_NAMES},
        "openings_file_sha256": {f"{stage}/{kind}": FILE_SHA256[stage, kind]
                                 for stage in SPEC_NAMES for kind in ("post", "break")},
        "prior_ball_states_checked": audit_prior_openings(),
        "actor_inference_options": INFERENCE,
        "sealed_promotion_criteria": (
            "candidate direct win rate > 50%, paired-rack direct gain 95% lower > 0; "
            "search24 point gain >= 0 and 95% lower >= -0.05; no invalid or "
            "cohort/seat regression"),
        "cloud_resource_created": False,
    }


def require_selection(saved: dict) -> dict:
    if (saved.get("runtime_sha256") != current_digest() or
            not saved.get("candidate_checkpoint_id") or
            not saved.get("candidate_training_id") or
            not saved.get("pilot_checkpoint_eval_id")):
        raise RuntimeError("Freeze one independently screened pilot checkpoint first")
    return saved


def select(client, checkpoint_id: str) -> dict:
    """Read-only cloud audit and local freeze; no paid gate resources."""
    digest = current_digest()
    project = project_id(client)
    if project != PROJECT_ID:
        raise RuntimeError("Search-guided gate project differs from source project")
    source_checkpoint(client, project)
    verify_deployment(client, project)
    pilot = json.loads(PILOT_STATE.read_text()) if PILOT_STATE.is_file() else {}
    training_id = pilot.get("pilot_training_id")
    train_bench = pilot.get("train_bench_id")
    eval_bench = pilot.get("eval_bench_id")
    baseline_eval = pilot.get("baseline_eval_id")
    candidate_eval = pilot.get("checkpoint_evals", {}).get(checkpoint_id)
    if not all((training_id, train_bench, eval_bench,
                baseline_eval, candidate_eval)):
        raise RuntimeError("Pilot, 75-state baseline, and candidate eval are required")
    checkpoint = verified_checkpoint(
        client, project=project, training_id=training_id,
        checkpoint_id=checkpoint_id, expected_bench_id=train_bench)
    if checkpoint.step_index != PILOT_STEPS:
        raise RuntimeError("Select the final five-step search-guided checkpoint")
    trained = audit_pilot_training(client, project=project,
                                   bench_id=train_bench, run_id=training_id)
    if not trained["group_signal"]["passed"]:
        raise RuntimeError("Pilot optimizer had insufficient nonflat reward groups")
    baseline = audit_pilot_eval(
        client, project=project, bench_id=eval_bench, run_id=baseline_eval,
        checkpoint_id=BASELINE_CHECKPOINT_ID, training_id=BASELINE_TRAINING_ID)
    candidate = audit_pilot_eval(
        client, project=project, bench_id=eval_bench, run_id=candidate_eval,
        checkpoint_id=checkpoint_id, training_id=training_id)
    screen = paired_checkpoint_gate(baseline, candidate)
    if not screen["passed"]:
        raise RuntimeError("Candidate failed its independent 60-state pilot screen")
    selected = {"runtime_sha256": digest,
                "candidate_training_id": training_id,
                "candidate_checkpoint_id": checkpoint_id,
                "pilot_checkpoint_eval_id": candidate_eval,
                "pilot_screen": screen}
    saved = read_state()
    if saved and any(saved.get(name) != value for name, value in selected.items()):
        raise RuntimeError("Promotion gate is already frozen to another candidate")
    saved.update(selected)
    write_state(saved)
    return selected


def _expected_runs(saved: dict, stage: str) -> dict[str, str]:
    return {"baseline": BASELINE_CHECKPOINT_ID,
            "candidate": saved["candidate_checkpoint_id"]}


def budget_gate(client, saved: dict, stage: str, *,
                allow_inflight: set[str] | None = None) -> dict:
    """Price the *whole* next stage and retain reserve before each submission."""
    require_selection(saved)
    if stage not in SPEC_NAMES:
        raise ValueError("Unknown budget stage")
    posted, by_run = posted_costs(client)
    for run_id in (CALIBRATION_EVAL_ID, saved["candidate_training_id"],
                   saved["pilot_checkpoint_eval_id"]):
        if by_run.get(run_id, 0.0) <= 0:
            raise RuntimeError(f"Prior search-guided charge has not posted: {run_id}")
    active = [row for row in in_flight_runs(client, project=PROJECT_ID)
              if row["id"] not in (allow_inflight or set())]
    if stage == "dev":
        projection = DEV_ALLOWANCE_USD
        unit = None
        fixed_usage = None
    else:
        report = require_dev_report(saved)
        records = saved.get("evals", {}).get("dev", {})
        if set(records) != {"baseline", "candidate"}:
            raise RuntimeError("Both strict development evaluations are required")
        dev_costs = [by_run.get(records[role], 0.0)
                     for role in ("baseline", "candidate")]
        if any(cost <= 0 for cost in dev_costs):
            raise RuntimeError("Both same-spec development bills must post first")
        games = 2 * GAME_COUNTS["dev"]
        managed_unit = sum(dev_costs) / games
        tokens_in = sum(row["fixed_usage"]["prompt_tokens_when_reported"]
                        for arm in ("baseline", "candidate")
                        for row in report[arm]["rows"])
        tokens_out = sum(row["fixed_usage"]["completion_tokens_when_reported"]
                         for arm in ("baseline", "candidate")
                         for row in report[arm]["rows"])
        fixed_calls = sum(row["fixed_usage"]["calls"]
                          for arm in ("baseline", "candidate")
                          for row in report[arm]["rows"])
        usage_calls = sum(row["fixed_usage"]["usage_reported_calls"]
                          for arm in ("baseline", "candidate")
                          for row in report[arm]["rows"])
        if fixed_calls < 1 or usage_calls != fixed_calls or \
                tokens_in <= 0 or tokens_out <= 0:
            raise RuntimeError("Development frozen-opponent token usage is incomplete")
        models = [row for row in client.evals.list_models().items
                  if row.base_model_slug == MODEL]
        if len(models) != 1:
            raise RuntimeError("Qwen token pricing is unavailable or ambiguous")
        input_price = float(models[0].pricing.input)
        output_price = float(models[0].pricing.output)
        if min(input_price, output_price) < 0:
            raise RuntimeError("Qwen token pricing is invalid")
        fixed_unit = ((tokens_in * input_price + tokens_out * output_price) /
                      1_000_000 / games)
        unit = max(HISTORICAL_QWEN_GAME_FLOOR_USD, managed_unit + fixed_unit)
        projection = COST_MARGIN * unit * (2 * GAME_COUNTS["confirm"])
        fixed_usage = {"calls": fixed_calls, "input_tokens": tokens_in,
                       "output_tokens": tokens_out,
                       "estimated_usd_per_game": round(fixed_unit, 6)}
    result = {
        "stage": stage, "posted_organization_usd": round(posted, 2),
        "prior_bills_posted": True,
        "same_spec_unit_usd": round(unit, 6) if unit is not None else None,
        "fixed_development_usage": fixed_usage,
        "projected_whole_stage_usd_with_margin": round(projection, 2),
        "reserve_usd": RESERVE_USD,
        "reported_starting_credit_usd": CEILING_USD,
        "visible_other_inflight_runs": active,
        "unposted_or_unknown_charges_included": False,
        "passes": posted + projection + RESERVE_USD <= CEILING_USD and not active,
    }
    if not result["passes"]:
        raise RuntimeError(f"Promotion gate budget failed: {json.dumps(result)}")
    return result


def diagnostic_case(index: int) -> tuple[str, int, str, int]:
    if type(index) is not int or not 0 <= index < len(DIAGNOSTICS):
        raise ValueError("Diagnostic index outside four representative games")
    return DIAGNOSTICS[index]


def audit_diagnostic(client, diagnostic_id: str, index: int) -> dict:
    kind, seed, opponent, seat = diagnostic_case(index)
    if client.diagnostics.get_status(diagnostic_id).status != "completed":
        raise RuntimeError("Promotion diagnostic has not completed")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    if (report.failure or report.base_model_slug != MODEL or
            len(report.tasks or []) != 1):
        raise RuntimeError("Promotion diagnostic did not complete one Qwen game")
    item = report.tasks[0]
    if (item.status != "completed" or item.termination_reason != "ENV_DONE" or
            item.reward not in (0.0, 1.0) or item.failure or
            not item.trajectory_id):
        raise RuntimeError("Promotion diagnostic lacks a native winner grade")
    actor = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                         include_reward_components=True)
    summary = json.loads(actor.reward_components[0].explanation)
    fixed_id = summary.get("fixed_trajectory_id")
    fixed = (client.trajectories.retrieve(fixed_id, include_steps=True)
             if opponent == "step49" and fixed_id else None)
    audited = audit_case(item, actor, fixed, stage="dev", kind=kind, seed=seed,
                         opponent=opponent, seat=seat)
    if audited["shots"] < 1 or audited["actor_calls"] < 1:
        raise RuntimeError("Diagnostic did not exercise a played actor shot")
    return audited


def require_diagnostics(client, saved: dict) -> None:
    records = saved.get("diagnostics", {})
    if set(records) != {str(i) for i in range(len(DIAGNOSTICS))}:
        raise RuntimeError("Four representative native diagnostics are required")
    for index in range(len(DIAGNOSTICS)):
        did = records[str(index)].get("id")
        if not did:
            raise RuntimeError("Promotion diagnostic receipt is missing")
        audit_diagnostic(client, did, index)


def do_diagnose(client, saved: dict, index: int) -> str:
    require_selection(saved)
    project = project_id(client)
    verify_deployment(client, project)
    budget_gate(client, saved, "dev")
    records = saved.setdefault("diagnostics", {})
    record = records.setdefault(str(index), {})
    if record.get("id"):
        return record["id"]
    if record.get("submitted"):
        raise RuntimeError("Diagnostic receipt may be lost; inspect Trajectory before retry")
    kind, seed, opponent, seat = diagnostic_case(index)
    with tempfile.TemporaryDirectory(prefix="pool-search-promotion-diag-") as directory:
        root = stage_runtime(directory)
        if runtime_digest(root) != saved["runtime_sha256"]:
            raise RuntimeError("Promotion runtime changed before diagnostic")
        task = task_spec("dev", kind, seed, opponent, seat).model_copy(
            update={"runtime": DockerfileBuild("Dockerfile")})
        record["submitted"] = True
        write_state(saved)
        receipt = start_task_diagnostic(
            client, task, agent_id=project, root=root, base_model_slug=MODEL,
            options={name: value for name, value in INFERENCE.items()
                     if not name.startswith("val_")})
        record["id"] = receipt.benchmark_diagnostic_id
        write_state(saved)
        return record["id"]


def require_dev_report(saved: dict) -> dict:
    record = saved.get("reports", {}).get("dev", {})
    path = REPORTS["dev"]
    if not path.is_file() or not record.get("sha256") or \
            hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise RuntimeError("Strict development report is absent or changed")
    result = json.loads(path.read_text())
    if (result.get("runtime_sha256") != saved["runtime_sha256"] or
            result.get("candidate_checkpoint_id") != saved["candidate_checkpoint_id"] or
            result.get("comparison", {}).get("development_screen", {}).get("passed")
            is not True):
        raise RuntimeError("Candidate did not pass the frozen development screen")
    return result


def require_spec(client, saved: dict, stage: str) -> tuple[str, str]:
    record = saved.get("specs", {}).get(stage, {})
    bench_id, pinned_hash = record.get("bench_id"), record.get("content_hash")
    if not bench_id or not pinned_hash or \
            not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError("Upload and ready the exact stage spec first")
    _, actual_hash = task_map(client, bench_id, stage)
    if actual_hash != pinned_hash:
        raise RuntimeError("Cloud runtime content hash changed")
    if stage == "confirm":
        dev_hash = saved.get("specs", {}).get("dev", {}).get("content_hash")
        if actual_hash != dev_hash:
            raise RuntimeError("Sealed stage uses another cloud runtime")
    return bench_id, actual_hash


def do_upload(client, saved: dict, stage: str, *, wait_seconds: int = 45) -> str | None:
    require_selection(saved)
    if stage == "confirm":
        require_dev_report(saved)
    require_diagnostics(client, saved)
    budget_gate(client, saved, stage)
    project = project_id(client)
    verify_deployment(client, project)
    record = saved.setdefault("specs", {}).setdefault(stage, {})
    if record.get("bench_id"):
        bench_id = record["bench_id"]
    else:
        with tempfile.TemporaryDirectory(prefix="pool-search-promotion-upload-") as directory:
            root = stage_runtime(directory)
            if runtime_digest(root) != saved["runtime_sha256"]:
                raise RuntimeError("Promotion runtime changed before upload")
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                operation = start_push(
                    client, build_spec(stage), agent_id=project, root=root,
                    build_images=True,
                    idempotency_key=key(saved, f"upload/{stage}"))
                record["operation_id"] = operation.id
                write_state(saved)
            try:
                result = operation.result(timeout=wait_seconds)
            except TimeoutError:
                return None
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError("Promotion upload finished without a spec ID")
            record["bench_id"] = bench_id
            write_state(saved)
    if not client.specs.retrieve_readiness(bench_id).ready:
        return bench_id
    _, content_hash = task_map(client, bench_id, stage)
    if record.get("content_hash") not in (None, content_hash):
        raise RuntimeError("Promotion spec content hash changed")
    record["content_hash"] = content_hash
    write_state(saved)
    return bench_id


def verify_started_baseline(client, saved: dict, stage: str,
                            bench_id: str) -> None:
    run_id = saved.get("evals", {}).get(stage, {}).get("baseline")
    if not run_id:
        raise RuntimeError("Submit the stage step49 control first")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status not in ("pending", "registered", "running", "completed") or
            run.agent_id != PROJECT_ID or run.bench_id != bench_id or
            run.base_model_slug != MODEL or
            run.parent_checkpoint_id != BASELINE_CHECKPOINT_ID or
            selection is None or selection.split != "test" or
            selection.available_task_count != GAME_COUNTS[stage] or
            selection.selected_task_count != GAME_COUNTS[stage] or
            run.options is None or any(getattr(run.options, name, None) != value
                                       for name, value in INFERENCE.items())):
        raise RuntimeError("Stage baseline has wrong checkpoint, spec, or options")


def do_submit(client, saved: dict, stage: str, role: str) -> str:
    require_selection(saved)
    if role not in ("baseline", "candidate"):
        raise ValueError("Submit role must be baseline or candidate")
    if stage == "confirm":
        require_dev_report(saved)
    require_diagnostics(client, saved)
    bench_id, _ = require_spec(client, saved, stage)
    project = project_id(client)
    verify_deployment(client, project)
    source_checkpoint(client, project)
    candidate = verified_checkpoint(
        client, project=project, training_id=saved["candidate_training_id"],
        checkpoint_id=saved["candidate_checkpoint_id"])
    if candidate.step_index != PILOT_STEPS:
        raise RuntimeError("Selected candidate is no longer final pilot checkpoint")
    if role == "candidate":
        verify_started_baseline(client, saved, stage, bench_id)
    records = saved.setdefault("evals", {}).setdefault(stage, {})
    if records.get(role):
        return records[role]
    allow = {records["baseline"]} if role == "candidate" else set()
    budget_gate(client, saved, stage, allow_inflight=allow)
    checkpoint_id = _expected_runs(saved, stage)[role]
    receipt = client.evals.create(
        bench_id=bench_id, base_model_slug=MODEL, task_split="test",
        parent_checkpoint_id=checkpoint_id, options=INFERENCE,
        display_name=(f"Search-guided promotion {stage} {role} "
                      f"{GAME_COUNTS[stage]} full games"),
        idempotency_key=key(saved, f"eval/{stage}/{role}/{bench_id}"))
    records[role] = receipt.eval_run_id
    write_state(saved)
    return receipt.eval_run_id


def do_report(client, saved: dict, stage: str, *, workers: int = 8) -> dict:
    require_selection(saved)
    bench_id, content_hash = require_spec(client, saved, stage)
    records = saved.get("evals", {}).get(stage, {})
    if set(records) != {"baseline", "candidate"}:
        raise RuntimeError("Both checkpoint runs are required for a paired report")
    if REPORTS[stage].exists():
        raise FileExistsError(f"Refusing to overwrite {REPORTS[stage]}")
    baseline = read_run(client, stage, bench_id, records["baseline"],
                        BASELINE_CHECKPOINT_ID, BASELINE_TRAINING_ID,
                        workers=workers)
    candidate = read_run(client, stage, bench_id, records["candidate"],
                         saved["candidate_checkpoint_id"],
                         saved["candidate_training_id"], workers=workers)
    if baseline["runtime_content_hash"] != content_hash or \
            candidate["runtime_content_hash"] != content_hash:
        raise RuntimeError("Audited run runtime differs from pinned upload")
    comparison = compare_runs(baseline, candidate)
    result = {
        "stage": stage, "runtime_sha256": saved["runtime_sha256"],
        "cloud_runtime_content_hash": content_hash,
        "candidate_checkpoint_id": saved["candidate_checkpoint_id"],
        "candidate_training_id": saved["candidate_training_id"],
        "baseline": baseline, "candidate": candidate,
        "comparison": comparison,
    }
    path = REPORTS[stage]
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)
    saved.setdefault("reports", {})[stage] = {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_state(saved)
    return {"report": str(path), "comparison": comparison,
            "run_ids": records}


def status(client, saved: dict) -> dict:
    result = {"selection": saved.get("candidate_checkpoint_id"),
              "runtime_sha256": saved.get("runtime_sha256"),
              "specs": saved.get("specs", {}),
              "diagnostics": {}, "evals": {},
              "reports": saved.get("reports", {})}
    for label, record in saved.get("diagnostics", {}).items():
        did = record.get("id")
        result["diagnostics"][label] = {
            "id": did,
            "status": client.diagnostics.get_status(did).status if did else
                      "receipt_missing" if record.get("submitted") else "not_submitted"}
    for stage, records in saved.get("evals", {}).items():
        result["evals"][stage] = {}
        for role, run_id in records.items():
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            result["evals"][stage][role] = {
                "id": run_id, "status": run.status,
                "terminal": progress.terminal_rollouts,
                "remaining": progress.remaining_rollouts}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "select", "budget", "diagnose",
                                            "upload", "submit", "status", "report"))
    parser.add_argument("--stage", choices=("dev", "confirm"))
    parser.add_argument("--role", choices=("baseline", "candidate"))
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--diag-index", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "select":
        if not args.checkpoint_id:
            parser.error("select requires --checkpoint-id")
        print(json.dumps(select(client, args.checkpoint_id), indent=2))
        return
    saved = read_state()
    if args.command == "status":
        print(json.dumps(status(client, saved), indent=2))
        return
    if args.command == "diagnose":
        if args.diag_index is None:
            parser.error("diagnose requires --diag-index 0..3")
        did = do_diagnose(client, saved, args.diag_index)
        print(json.dumps({"diagnostic_id": did}, indent=2))
        return
    if args.stage is None:
        parser.error(f"{args.command} requires --stage dev or confirm")
    if args.command == "budget":
        print(json.dumps(budget_gate(client, saved, args.stage), indent=2))
    elif args.command == "upload":
        bid = do_upload(client, saved, args.stage)
        print(json.dumps({"bench_id": bid,
                          "url": links.spec(PROJECT_ID, bid) if bid else None}, indent=2))
    elif args.command == "submit":
        if args.role is None:
            parser.error("submit requires --role baseline or candidate")
        run_id = do_submit(client, saved, args.stage, args.role)
        print(json.dumps({"run_id": run_id,
                          "url": links.evaluation(run_id)}, indent=2))
    else:
        print(json.dumps(do_report(client, saved, args.stage,
                                   workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
