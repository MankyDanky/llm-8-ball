"""Select and evaluate a v19 checkpoint on fresh full games.

`plan` and `select` make no paid cloud calls. `upload` and `submit` require
`--paid`; submissions return immediately and run detached on Trajectory.
This launcher enforces posted-bill caps and keeps confirmation racks sealed
until a complete development report passes its predeclared screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import checked_client, posted_costs
from diverse_collection_v3_pilot import require
from v19_full_game_eval.harness import MODEL, PROJECT_ID, TRAIN_RUN_ID
from v19_full_game_eval.openings import audit_prior_openings, path
from v19_full_game_eval.packaging import runtime_digest, stage_runtime
from v19_full_game_eval.report import read_run
from v19_full_game_eval.spec import (build_spec, evaluation_options, identities,
                                     SPEC_NAME)
from v19_full_game_eval import spec_parent


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-v19-full-game-eval-state.json"
REPORT = {stage: ROOT / f"v19_full_game_{stage}_report.json" for stage in
          ("dev", "confirm")}
PARENT_REPORT = {stage: ROOT / f"v19_full_game_parent_{stage}_report.json"
                 for stage in ("dev", "confirm")}
ORG = "sf-hackathon"
STEPS = (0, 5, 10, 15, 20)
PARENT_CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
PLAYABLE_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
HISTORICAL_200_GAME_CREDITS = Decimal("17.37907528")
FIXED_DEPLOYMENT_PER_GAME_PAD = Decimal("0.0045")
PRICE_MULTIPLIER = Decimal("3")
UPLOAD_CAP = {"dev": Decimal("2"), "confirm": Decimal("2")}
EVAL_CAP = {"dev": Decimal("6"), "confirm": Decimal("60")}
TOTAL_EVAL_CAP = Decimal("70")
PARENT_EVAL_CAP = {"dev": Decimal("6"), "confirm": Decimal("30")}
PARENT_TOTAL_CAP = Decimal("40")
ALL_EVAL_CAP = TOTAL_EVAL_CAP + PARENT_TOTAL_CAP
PARENT_DEPLOY_CAP = Decimal("2")
PILOT_TRAIN_RUN_ID = "trn_b07b1d247325418f84588877df4d80e2"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_state(state: dict) -> None:
    temporary = STATE.with_suffix(STATE.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(STATE)


def key(stage: str, operation: str, checkpoint_id: str) -> str:
    value = f"{ORG}/{PROJECT_ID}/{TRAIN_RUN_ID}/{checkpoint_id}/{stage}/{operation}/v1"
    return str(uuid5(NAMESPACE_URL, value))


def projection(stage: str) -> Decimal:
    per_game = HISTORICAL_200_GAME_CREDITS / 200
    return PRICE_MULTIPLIER * (per_game + FIXED_DEPLOYMENT_PER_GAME_PAD) * len(
        identities(stage))


def posted_bills(client, state: dict) -> dict[str, Decimal]:
    _total, by_run = posted_costs(client)
    training_bill = Decimal(str(by_run.get(TRAIN_RUN_ID, 0)))
    require(training_bill <= Decimal("50"),
            "Posted v19 training bill crossed its 50-credit stage cap")
    billed = {}
    billed["v19-training-reference"] = training_bill
    for stage in SPEC_NAME:
        record = state.get("stages", {}).get(stage, {})
        billed[f"upload-{stage}"] = sum(
            (Decimal(str(by_run.get(resource, 0))) for resource in
             (record.get("operation_id"), record.get("bench_id")) if resource),
            Decimal(0))
        billed[f"eval-{stage}"] = Decimal(str(by_run.get(record.get("eval_id"), 0)))
        require(billed[f"upload-{stage}"] <= UPLOAD_CAP[stage],
                f"Posted {stage} image bill exceeds cap")
        require(billed[f"eval-{stage}"] <= EVAL_CAP[stage],
                f"Posted {stage} evaluation bill exceeds cap")
        parent = state.get("parent_stages", {}).get(stage, {})
        billed[f"upload-parent-{stage}"] = sum(
            (Decimal(str(by_run.get(resource, 0))) for resource in
             (parent.get("operation_id"), parent.get("bench_id")) if resource),
            Decimal(0))
        billed[f"eval-parent-{stage}"] = Decimal(str(by_run.get(parent.get("eval_id"), 0)))
        require(billed[f"upload-parent-{stage}"] <= UPLOAD_CAP[stage],
                f"Posted parent {stage} image bill exceeds cap")
        require(billed[f"eval-parent-{stage}"] <= PARENT_EVAL_CAP[stage],
                f"Posted parent {stage} evaluation bill exceeds cap")
    deployment_id = state.get("parent_deployment", {}).get("deployment_id")
    billed["parent-deployment"] = Decimal(str(by_run.get(deployment_id, 0)))
    require(billed["parent-deployment"] <= PARENT_DEPLOY_CAP,
            "Posted parent test deployment bill exceeds cap")
    base = sum((value for label, value in billed.items()
                if "parent" not in label and label != "v19-training-reference"),
               Decimal(0))
    parent_total = sum((value for label, value in billed.items() if "parent" in label),
                       Decimal(0))
    require(base <= TOTAL_EVAL_CAP and parent_total <= PARENT_TOTAL_CAP and
            base + parent_total <= ALL_EVAL_CAP,
            "Posted full-game gate bill exceeds overall caps")
    return billed


def select_checkpoint(client) -> dict:
    run = client.rl.runs.retrieve(TRAIN_RUN_ID)
    progress = client.rl.runs.progress(TRAIN_RUN_ID)
    require(run.agent_id == PROJECT_ID and run.base_model_slug == MODEL and
            run.status == "succeeded" and progress.total_steps == 20 and
            progress.completed_steps == 20,
            "v19 training run is not complete or bound to project")
    rounds = list(client.rl.rewards.list_held_out_rewards(TRAIN_RUN_ID))
    require(sorted(row.step for row in rounds) == list(STEPS),
            "Missing or extra v19 validation rounds")
    scores = {}
    for row in rounds:
        require(row.round_completed is True and row.expected_samples == 72 and
                row.completed_samples == 72 and row.failed_samples == 0 and
                row.cancelled_samples == 0 and
                type(row.held_out_reward) in (int, float) and
                math.isfinite(row.held_out_reward),
                f"Incomplete or failed held-out validation at step {row.step}")
        scores[row.step] = float(row.held_out_reward)
    # A 0.01 reward difference is treated as a tie; favor fewer updates.
    best = max(scores[step] for step in STEPS if step > 0)
    selected_step = min(step for step in STEPS if step > 0 and
                        scores[step] >= best - 0.01)
    checkpoints = [item for item in client.rl.checkpoints.list(TRAIN_RUN_ID)
                   if item.step_index == selected_step]
    require(len(checkpoints) == 1 and checkpoints[0].is_deployable and
            checkpoints[0].training_run_id == TRAIN_RUN_ID and
            checkpoints[0].base_model_slug == MODEL,
            "Selected optimizer step has no unique deployable checkpoint")
    selected = checkpoints[0]
    exact = client.rl.checkpoints.retrieve(TRAIN_RUN_ID, step_index=selected_step)
    require(exact.checkpoint_id == selected.checkpoint_id and exact.is_deployable,
            "Checkpoint ID differs from selected optimizer step")
    return {"training_id": TRAIN_RUN_ID,
            "checkpoint_id": selected.checkpoint_id,
            "checkpoint_step": selected_step,
            "selection": "max complete 72-state held-out reward; within 0.01 choose earliest nonzero step",
            "validation_scores": {str(step): scores[step] for step in STEPS},
            "validation_delta_from_step0": scores[selected_step] - scores[0],
            "parent_checkpoint_id": PARENT_CHECKPOINT_ID,
            "playable_checkpoint_id": PLAYABLE_CHECKPOINT_ID}


def plan() -> dict:
    audit_prior_openings()
    return {"training_id": TRAIN_RUN_ID,
            "selection_steps": STEPS,
            "development": {"games": len(identities("dev")),
                            "opponents": ["step49"],
                            "fixture_sha256": sha(path("dev")),
                            "projected_credits": str(projection("dev")),
                            "eval_cap_credits": str(EVAL_CAP["dev"])},
            "confirmation": {"games": len(identities("confirm")),
                             "opponents": ["step49", "search8"],
                             "fixture_sha256": sha(path("confirm")),
                             "projected_credits": str(projection("confirm")),
                             "eval_cap_credits": str(EVAL_CAP["confirm"])},
            "projected_total_evaluation_credits": str(
                projection("dev") + projection("confirm")),
            "upload_caps_credits": {stage: str(value) for stage, value in UPLOAD_CAP.items()},
            "posted_bill_total_cap_credits": str(TOTAL_EVAL_CAP),
            "optional_direct_parent": {
                "requires_pinned_pilot_test_deployment": True,
                "development_games": len(spec_parent.identities("dev")),
                "confirmation_games": len(spec_parent.identities("confirm")),
                "projected_credits": str(
                    PRICE_MULTIPLIER *
                    (HISTORICAL_200_GAME_CREDITS / 200 + FIXED_DEPLOYMENT_PER_GAME_PAD) *
                    (len(spec_parent.identities("dev")) +
                     len(spec_parent.identities("confirm")))),
                "posted_bill_cap_credits": str(PARENT_TOTAL_CAP)},
            "optional_parent_deployment_cap_credits": str(PARENT_DEPLOY_CAP),
            "paid_calls_required": False}


def require_selected(state: dict) -> dict:
    selection = state.get("selection")
    require(isinstance(selection, dict) and selection.get("training_id") == TRAIN_RUN_ID and
            selection.get("checkpoint_id") and
            selection.get("checkpoint_step") in STEPS[1:],
            "Select a completed v19 checkpoint first")
    return selection


def require_dev_passed(state: dict) -> None:
    report = state.get("stages", {}).get("dev", {}).get("report", {})
    require(report.get("screen_passed") is True and
            report.get("checkpoint_id") == state["selection"]["checkpoint_id"] and
            report.get("games") == len(identities("dev")),
            "Complete the 16-game fresh development screen before confirmation")


def checked_parent_deployment(client, deployment_id: str) -> None:
    deployment = client.deployments.retrieve(deployment_id)
    require(deployment.status in {"PENDING", "DEPLOYING", "DEPLOYED"} and
            deployment.deployment_id == deployment_id and
            deployment.agent_id == PROJECT_ID and
            deployment.checkpoint_id == PARENT_CHECKPOINT_ID and
            deployment.base_model_slug == MODEL and
            deployment.role == "test" and deployment.test_model_slug,
            "Parent deployment is not the exact pilot-v14 training parent")


def checked_parent_checkpoint(client) -> None:
    run = client.rl.runs.retrieve(PILOT_TRAIN_RUN_ID)
    checkpoint = client.rl.checkpoints.retrieve(PILOT_TRAIN_RUN_ID, step_index=10)
    require(run.status == "succeeded" and run.agent_id == PROJECT_ID and
            run.base_model_slug == MODEL and
            checkpoint.checkpoint_id == PARENT_CHECKPOINT_ID and
            checkpoint.training_run_id == PILOT_TRAIN_RUN_ID and
            checkpoint.step_index == 10 and checkpoint.base_model_slug == MODEL and
            checkpoint.is_deployable,
            "Pilot parent is not the pinned completed step-10 checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "select", "upload-dev",
                                           "submit-dev", "report-dev",
                                           "upload-confirm", "submit-confirm",
                                           "report-confirm", "upload-parent-dev",
                                           "submit-parent-dev", "report-parent-dev",
                                           "upload-parent-confirm", "submit-parent-confirm",
                                           "report-parent-confirm", "deploy-parent",
                                           "status-parent", "undeploy-parent"))
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--parent-deployment-id")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    client = checked_client()
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    state = read_state()
    links = PlatformLinks(ORG)
    if args.command == "select":
        selection = select_checkpoint(client)
        require(state.get("selection", selection) == selection,
                "An earlier checkpoint selection is already frozen")
        state["selection"] = selection
        save_state(state)
        print(json.dumps(selection, indent=2))
        return
    if args.command in ("deploy-parent", "status-parent", "undeploy-parent"):
        checked_parent_checkpoint(client)
        posted = posted_bills(client, state)
        saved = state.setdefault("parent_deployment", {})
        if saved.get("deleted"):
            require(args.command == "status-parent",
                    "The isolated parent deployment has already been removed")
            print(json.dumps({"deployment_id": saved.get("deployment_id"),
                              "status": "REMOVED"}, indent=2))
            return
        if args.command == "deploy-parent" and not saved.get("deployment_id"):
            require(args.paid, "Creating the isolated parent deployment requires --paid")
            created = client.deployments.create(
                checkpoint_id=PARENT_CHECKPOINT_ID,
                test_model_slug="eb19-parent-" +
                                hashlib.sha256(PARENT_CHECKPOINT_ID.encode()).hexdigest()[:10],
                agent_id=PROJECT_ID,
                idempotency_key=key("parent", "deploy", PARENT_CHECKPOINT_ID))
            require(created.deployment_id, "Parent test deployment returned no ID")
            saved["deployment_id"] = created.deployment_id
            save_state(state)
        deployment_id = saved.get("deployment_id")
        if args.command == "undeploy-parent":
            require(args.paid, "Removing the isolated deployment requires --paid")
            require(deployment_id, "No isolated parent deployment to remove")
            for stage_name in ("dev", "confirm"):
                eval_id = state.get("parent_stages", {}).get(stage_name, {}).get("eval_id")
                if eval_id:
                    run = client.evals.runs.retrieve(eval_id)
                    require(run.status in {"completed", "failed", "cancelled", "canceled"},
                            f"Parent {stage_name} evaluation is still using the deployment")
            checked_parent_deployment(client, deployment_id)
            client.deployments.delete(deployment_id)
            saved["deleted"] = True
            save_state(state)
            print(json.dumps({"deployment_id": deployment_id,
                              "status": "REMOVED",
                              "url": links.deployment(deployment_id)}, indent=2))
            return
        if deployment_id:
            checked_parent_deployment(client, deployment_id)
            deployment = client.deployments.retrieve(deployment_id)
            print(json.dumps({"deployment_id": deployment_id,
                              "status": deployment.status,
                              "checkpoint_id": PARENT_CHECKPOINT_ID,
                              "url": links.deployment(deployment_id),
                              "posted_bills": {k: str(v) for k, v in posted.items()}},
                             indent=2))
        else:
            print(json.dumps({"deployment_id": None}, indent=2))
        return
    if args.command.startswith(("upload-", "submit-")):
        require(args.paid, "Cloud uploads and evaluations require --paid")
    selection = require_selected(state)
    stage = "dev" if args.command.endswith("dev") else "confirm"
    is_parent = "parent" in args.command
    if stage == "confirm":
        require_dev_passed(state)
        if is_parent:
            parent_dev = state.get("parent_stages", {}).get("dev", {}).get("report", {})
            require(parent_dev.get("screen_passed") is True,
                    "Complete the paired parent development screen first")
    posted = posted_bills(client, state)
    record = state.setdefault("parent_stages" if is_parent else "stages", {}).setdefault(stage, {})
    checkpoint_id = selection["checkpoint_id"]
    parent_deployment_id = None
    if is_parent:
        parent_deployment_id = (args.parent_deployment_id or
                                record.get("parent_deployment_id") or
                                state.get("parent_deployment", {}).get(
                                    "deployment_id") or
                                state.get("parent_stages", {}).get("dev", {}).get(
                                    "parent_deployment_id"))
        require(isinstance(parent_deployment_id, str) and
                parent_deployment_id.startswith("dpy_"),
                "Provide --parent-deployment-id for the pinned pilot test deployment")
        require(record.get("parent_deployment_id", parent_deployment_id) ==
                parent_deployment_id,
                "Parent comparison is pinned to another deployment")
        checked_parent_deployment(client, parent_deployment_id)
        require(client.deployments.retrieve(parent_deployment_id).status == "DEPLOYED",
                "Parent deployment is still starting")
        record["parent_deployment_id"] = parent_deployment_id
    if args.command.startswith("report-"):
        require(record.get("bench_id") and record.get("eval_id") and
                record.get("runtime_content_hash") and
                record.get("checkpoint_id") == checkpoint_id,
                "No pinned complete evaluation to report")
        report = read_run(client, stage=stage, bench_id=record["bench_id"],
                          run_id=record["eval_id"], checkpoint_id=checkpoint_id,
                          expected_runtime_hash=record["runtime_content_hash"],
                          parent_deployment_id=parent_deployment_id)
        report_path = PARENT_REPORT[stage] if is_parent else REPORT[stage]
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        record["report"] = {key: value for key, value in report.items()
                            if key != "rows"}
        record["report_sha256"] = sha(report_path)
        save_state(state)
        print(json.dumps({"report": str(report_path),
                          "sha256": record["report_sha256"],
                          "eval_id": record["eval_id"],
                          "url": links.evaluation(record["eval_id"]),
                          "gates": report.get("checks"),
                          "screen_passed": report.get("screen_passed"),
                          "promotion_passed": report.get("promotion_passed"),
                          "parent_improvement_passed": report.get("parent_improvement_passed"),
                          "opponents": report["opponents"]}, indent=2))
        return
    if args.command.startswith("upload-"):
        with tempfile.TemporaryDirectory(prefix=f"v19-full-game-{stage}-") as directory:
            runtime = stage_runtime(directory, stage=stage)
            runtime_sha = runtime_digest(runtime)
            require(record.get("runtime_sha256", runtime_sha) == runtime_sha,
                    "Previously uploaded runtime has changed")
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                require((projection(stage) if not is_parent else
                         PRICE_MULTIPLIER *
                         (HISTORICAL_200_GAME_CREDITS / 200 +
                          FIXED_DEPLOYMENT_PER_GAME_PAD) *
                         len(spec_parent.identities(stage))) <=
                        (PARENT_EVAL_CAP[stage] if is_parent else EVAL_CAP[stage]),
                        "Projected game cost exceeds stage cap")
                operation = start_push(
                    client, (spec_parent.build_spec(stage, parent_deployment_id)
                             if is_parent else build_spec(stage)), agent_id=PROJECT_ID,
                    root=runtime, build_images=True,
                    idempotency_key=key(stage, "upload-parent" if is_parent else
                                        "upload", checkpoint_id))
                record["operation_id"] = operation.id
                record["runtime_sha256"] = runtime_sha
                save_state(state)
            result = operation.result(timeout=45 * 60)
            record["bench_id"] = result.status.bench_id
            runtimes = list(client.specs.runtimes.list(record["bench_id"]))
            require(len(runtimes) == 1 and runtimes[0].content_hash,
                    "Uploaded runtime lacks a unique cloud content hash")
            record["runtime_content_hash"] = runtimes[0].content_hash
            save_state(state)
        print(json.dumps({"bench_id": record["bench_id"],
                          "runtime_sha256": runtime_sha,
                          "posted_bills": {k: str(v) for k, v in posted.items()}}, indent=2))
        return
    require(record.get("bench_id") and record.get("runtime_sha256"),
            "Upload the frozen stage spec first")
    bench = client.specs.retrieve(record["bench_id"])
    require(bench.agent_id == PROJECT_ID and
            bench.name == (spec_parent.SPEC_NAME[stage] if is_parent else
                           SPEC_NAME[stage]) and
            client.specs.retrieve_readiness(record["bench_id"]).ready,
            "Cloud spec is not the selected ready benchmark")
    if not record.get("eval_id"):
        stage_projection = (PRICE_MULTIPLIER *
                            (HISTORICAL_200_GAME_CREDITS / 200 +
                             FIXED_DEPLOYMENT_PER_GAME_PAD) *
                            len(spec_parent.identities(stage)) if is_parent else
                            projection(stage))
        require(stage_projection <= (PARENT_EVAL_CAP[stage] if is_parent else
                                     EVAL_CAP[stage]),
                "Projected game cost exceeds stage cap")
        receipt = client.evals.create(
            bench_id=record["bench_id"], base_model_slug=MODEL,
            parent_checkpoint_id=checkpoint_id, task_split="test",
            options=evaluation_options(stage),
            display_name=f"V19 full-game {stage} step{selection['checkpoint_step']}",
            idempotency_key=key(stage, "eval-parent" if is_parent else "eval",
                                checkpoint_id))
        record["eval_id"] = receipt.eval_run_id
        record["checkpoint_id"] = checkpoint_id
        save_state(state)
    print(json.dumps({"eval_id": record["eval_id"],
                      "url": links.evaluation(record["eval_id"]),
                      "checkpoint_id": checkpoint_id,
                      "projected_credits": str(
                          PRICE_MULTIPLIER *
                          (HISTORICAL_200_GAME_CREDITS / 200 +
                           FIXED_DEPLOYMENT_PER_GAME_PAD) *
                          len(spec_parent.identities(stage)) if is_parent else
                          projection(stage)),
                      "posted_bills": {k: str(v) for k, v in posted.items()}}, indent=2))


if __name__ == "__main__":
    main()
