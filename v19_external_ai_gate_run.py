"""Offline-plannable, detached Claude/GPT full-game gate for selected v19 Qwen.

No cloud mutation occurs on import. `plan` is offline. Paid commands require
`--paid`, a pinned v19 checkpoint, and a native-valid fresh 16-game Qwen
development screen. External confirmation requires native-valid development
matches against both external models. All spending uses posted-bill caps.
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
from v19_external_ai_gate.harness import MODEL, PROJECT_ID
from v19_external_ai_gate.openings import (audit_prior_openings,
                                           game_identities, path)
from v19_external_ai_gate.packaging import runtime_digest, stage_runtime
from v19_external_ai_gate.report import read_run, task_map
from v19_external_ai_gate.spec import MODELS, OPTIONS, build_spec
from v19_full_game_eval_run import (REPORT as FULL_GAME_REPORT,
                                    STATE as FULL_GAME_STATE,
                                    TRAIN_RUN_ID)


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-v19-external-ai-gate-state.json"
REPORT = {stage: {model: ROOT / f"v19_external_{stage}_{model}_report.json"
                  for model in MODELS} for stage in ("dev", "confirm")}
ORG = "sf-hackathon"
HISTORICAL_100_GAME_CREDITS = {
    "claude": Decimal("8.079910139466666"),
    "gpt": Decimal("5.8036153999166675"),
}
PRICE_MULTIPLIER = Decimal("4")
FIXED_DEPLOYMENT_PER_GAME_PAD = Decimal("0.0045")
UPLOAD_CAP = {"dev": Decimal("2"), "confirm": Decimal("2")}
EVAL_CAP = {"dev": Decimal("8"), "confirm": Decimal("34")}
DEPLOYMENT_CAP = Decimal("2")
TOTAL_CAP = Decimal("50")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_state(state: dict) -> None:
    temporary = STATE.with_suffix(STATE.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    temporary.replace(STATE)


def key(stage: str, operation: str, checkpoint_id: str) -> str:
    encoded = f"{ORG}/{PROJECT_ID}/{TRAIN_RUN_ID}/{checkpoint_id}/external-ai/{stage}/{operation}/v1"
    return str(uuid5(NAMESPACE_URL, encoded))


def historical_projection(stage: str) -> Decimal:
    games = len(game_identities(stage))
    return sum((PRICE_MULTIPLIER * games *
                (HISTORICAL_100_GAME_CREDITS[model] / 100 +
                 FIXED_DEPLOYMENT_PER_GAME_PAD)
                for model in MODELS), Decimal(0))


def posted_bills(client, state: dict) -> tuple[dict[str, Decimal], dict]:
    _total, by_run = posted_costs(client)
    bills = {}
    deployment_id = state.get("candidate_deployment", {}).get("deployment_id")
    bills["deployment"] = Decimal(str(by_run.get(deployment_id, 0)))
    require(bills["deployment"] <= DEPLOYMENT_CAP,
            "Posted external test deployment bill exceeds cap")
    for stage in ("dev", "confirm"):
        record = state.get("stages", {}).get(stage, {})
        bills[f"upload-{stage}"] = sum(
            (Decimal(str(by_run.get(resource, 0))) for resource in
             (record.get("operation_id"), record.get("bench_id")) if resource),
            Decimal(0))
        require(bills[f"upload-{stage}"] <= UPLOAD_CAP[stage],
                f"Posted external {stage} image bill exceeds cap")
        for model in MODELS:
            run_id = record.get("evals", {}).get(model)
            bills[f"eval-{stage}-{model}"] = Decimal(str(by_run.get(run_id, 0)))
        require(sum((bills[f"eval-{stage}-{model}"] for model in MODELS),
                    Decimal(0)) <= EVAL_CAP[stage],
                f"Posted external {stage} games exceed cap")
    require(sum(bills.values(), Decimal(0)) <= TOTAL_CAP,
            "Posted external gate bill exceeds total cap")
    return bills, by_run


def projection(stage: str, state: dict,
               by_run: dict | None = None) -> Decimal:
    games = len(game_identities(stage))
    result = Decimal(0)
    for model in MODELS:
        unit = HISTORICAL_100_GAME_CREDITS[model] / 100
        if stage == "confirm" and by_run is not None:
            dev_id = state.get("stages", {}).get("dev", {}).get("evals", {}).get(model)
            posted_dev = Decimal(str(by_run.get(dev_id, 0)))
            if posted_dev > 0:
                unit = max(unit, posted_dev / len(game_identities("dev")))
        result += PRICE_MULTIPLIER * games * (
            unit + FIXED_DEPLOYMENT_PER_GAME_PAD)
    return result


def checked_full_game_dev() -> dict:
    require(FULL_GAME_STATE.is_file() and FULL_GAME_REPORT["dev"].is_file(),
            "Fresh v19 Qwen full-game development report is required")
    state = json.loads(FULL_GAME_STATE.read_text())
    selection = state.get("selection", {})
    receipt = state.get("stages", {}).get("dev", {})
    report = json.loads(FULL_GAME_REPORT["dev"].read_text())
    require(selection.get("training_id") == TRAIN_RUN_ID and
            selection.get("checkpoint_id") and
            receipt.get("report_sha256") == sha(FULL_GAME_REPORT["dev"]) and
            report.get("checkpoint_id") == selection["checkpoint_id"] and
            receipt.get("eval_id") == report.get("run_id") and
            report.get("native_env_done") == 16 and
            report.get("failed_rollouts") == 0 and
            report.get("games") == 16 and
            report.get("screen_passed") is True and
            len(report.get("rows", [])) == 16,
            "Fresh v19 full-game development validity screen did not pass")
    return {"checkpoint_id": selection["checkpoint_id"],
            "checkpoint_step": selection["checkpoint_step"],
            "dev_eval_id": report["run_id"],
            "dev_report_sha256": receipt["report_sha256"]}


def checked_candidate(client, identity: dict) -> None:
    checkpoint = client.rl.checkpoints.retrieve(
        TRAIN_RUN_ID, step_index=identity["checkpoint_step"])
    require(checkpoint.checkpoint_id == identity["checkpoint_id"] and
            checkpoint.training_run_id == TRAIN_RUN_ID and
            checkpoint.base_model_slug == MODEL and checkpoint.is_deployable,
            "Selected v19 candidate checkpoint changed")


def checked_deployment(client, deployment_id: str, checkpoint_id: str,
                       *, ready: bool) -> object:
    deployment = client.deployments.retrieve(deployment_id)
    require(deployment.status in {"PENDING", "DEPLOYING", "DEPLOYED"} and
            deployment.deployment_id == deployment_id and
            deployment.agent_id == PROJECT_ID and
            deployment.checkpoint_id == checkpoint_id and
            deployment.base_model_slug == MODEL and
            deployment.role == "test" and deployment.test_model_slug,
            "Candidate test deployment differs from selected v19 weights")
    if ready:
        require(deployment.status == "DEPLOYED",
                "Candidate test deployment is still starting")
    return deployment


def checked_models(client) -> None:
    available = {row.base_model_slug: row for row in client.evals.list_options().models}
    require(all(slug in available and "minimal" in
                available[slug].options["reasoning_effort"].choices
                for slug in MODELS.values()),
            "Claude and GPT must support pinned minimal reasoning settings")


def require_external_dev(state: dict) -> None:
    record = state.get("stages", {}).get("dev", {})
    for model in MODELS:
        report_path = REPORT["dev"][model]
        receipt = record.get("reports", {}).get(model, {})
        require(report_path.is_file() and
                receipt.get("sha256") == sha(report_path),
                f"Missing native-valid external development report for {model}")
        report = json.loads(report_path.read_text())
        require(report.get("validity_gate_passed") is True and
                report.get("native_env_done") == 8 and
                report.get("failed_rollouts") == 0 and
                report.get("checkpoint_id") == state["identity"]["checkpoint_id"] and
                report.get("eval_id") == record.get("evals", {}).get(model),
                f"External development run for {model} is incomplete")


def plan() -> dict:
    return {"models": MODELS, "training_id": TRAIN_RUN_ID,
            "prerequisite": "selected checkpoint plus complete 16-game fresh full-game development validity screen",
            "dev": {"racks": 4, "games_per_model": 8,
                    "fixture_sha256": sha(path("dev")),
                    "padded_projection_credits": str(historical_projection("dev")),
                    "eval_cap_credits": str(EVAL_CAP["dev"])},
            "confirm": {"racks": 25, "games_per_model": 50,
                        "fixture_sha256": sha(path("confirm")),
                        "padded_projection_credits": str(historical_projection("confirm")),
                        "eval_cap_credits": str(EVAL_CAP["confirm"])},
            "upload_caps_credits": {stage: str(value)
                                    for stage, value in UPLOAD_CAP.items()},
            "deployment_cap_credits": str(DEPLOYMENT_CAP),
            "total_posted_bill_cap_credits": str(TOTAL_CAP),
            "provider_autostop": False,
            "no_cloud_resource_created": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "deploy-candidate",
                                           "status-candidate", "undeploy-candidate",
                                           "upload-dev", "eval-dev", "report-dev",
                                           "upload-confirm", "eval-confirm",
                                           "report-confirm"))
    parser.add_argument("--model", choices=tuple(MODELS))
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        audit_prior_openings()
        print(json.dumps(plan(), indent=2))
        return
    state = read_state()
    if args.command == "status":
        print(json.dumps(state, indent=2))
        return
    identity = checked_full_game_dev()
    require(state.get("identity", identity) == identity,
            "External gate is pinned to another candidate or development report")
    state["identity"] = identity
    client = checked_client()
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    checked_candidate(client, identity)
    links = PlatformLinks(ORG)
    bills, by_run = posted_bills(client, state)
    saved_deployment = state.setdefault("candidate_deployment", {})
    if args.command in {"deploy-candidate", "status-candidate", "undeploy-candidate"}:
        if saved_deployment.get("deleted"):
            require(args.command == "status-candidate",
                    "Isolated candidate deployment was already removed")
            print(json.dumps({"deployment_id": saved_deployment.get("deployment_id"),
                              "status": "REMOVED"}, indent=2))
            return
        if args.command == "deploy-candidate" and not saved_deployment.get("deployment_id"):
            require(args.paid, "Creating an isolated test deployment requires --paid")
            created = client.deployments.create(
                checkpoint_id=identity["checkpoint_id"],
                test_model_slug="eb19-ext-" +
                                hashlib.sha256(identity["checkpoint_id"].encode()).hexdigest()[:12],
                agent_id=PROJECT_ID,
                idempotency_key=key("candidate", "deploy", identity["checkpoint_id"]))
            require(created.deployment_id, "Candidate deployment returned no ID")
            saved_deployment["deployment_id"] = created.deployment_id
            save_state(state)
        deployment_id = saved_deployment.get("deployment_id")
        if args.command == "undeploy-candidate":
            require(args.paid and deployment_id,
                    "Removing isolated test deployment requires --paid and an ID")
            for stage in ("dev", "confirm"):
                stage_record = state.get("stages", {}).get(stage, {})
                for model, run_id in stage_record.get("evals", {}).items():
                    run = client.evals.runs.retrieve(run_id)
                    require(run.status in {"completed", "failed", "cancelled", "canceled"},
                            "An external eval still uses candidate deployment")
                    if run.status == "completed":
                        receipt = stage_record.get("reports", {}).get(model, {})
                        report_path = REPORT[stage][model]
                        require(report_path.is_file() and
                                receipt.get("sha256") == sha(report_path),
                                "Save native external report before removing deployment")
            checked_deployment(client, deployment_id, identity["checkpoint_id"], ready=False)
            client.deployments.delete(deployment_id)
            saved_deployment["deleted"] = True
            save_state(state)
            print(json.dumps({"deployment_id": deployment_id,
                              "status": "REMOVED"}, indent=2))
            return
        if deployment_id:
            deployment = checked_deployment(
                client, deployment_id, identity["checkpoint_id"], ready=False)
            print(json.dumps({"deployment_id": deployment_id,
                              "status": deployment.status,
                              "url": links.deployment(deployment_id),
                              "posted_bills": {k: str(v) for k, v in bills.items()}},
                             indent=2))
        else:
            print(json.dumps({"deployment_id": None}, indent=2))
        return
    require(not saved_deployment.get("deleted") and saved_deployment.get("deployment_id"),
            "Create and retain the isolated selected-v19 deployment first")
    deployment_id = saved_deployment["deployment_id"]
    checked_deployment(client, deployment_id, identity["checkpoint_id"], ready=True)
    stage = "dev" if args.command.endswith("dev") else "confirm"
    if stage == "confirm":
        require_external_dev(state)
    record = state.setdefault("stages", {}).setdefault(stage, {})
    record["deployment_id"] = deployment_id
    record["checkpoint_id"] = identity["checkpoint_id"]
    if args.command.startswith("report-"):
        require(args.model in MODELS, "Choose --model for one report")
        run_id = record.get("evals", {}).get(args.model)
        require(run_id and record.get("bench_id") and record.get("runtime_content_hash"),
                "No pinned native external eval to report")
        report = read_run(client, record["bench_id"], run_id,
                          stage=stage, model=args.model,
                          deployment_id=deployment_id,
                          checkpoint_id=identity["checkpoint_id"],
                          expected_runtime_hash=record["runtime_content_hash"])
        path = REPORT[stage][args.model]
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        record.setdefault("reports", {})[args.model] = {
            "sha256": sha(path), "eval_id": run_id,
            "qwen_score": report["qwen_score"],
            "native_env_done": report["native_env_done"]}
        save_state(state)
        print(json.dumps({"report": str(path), "sha256": sha(path),
                          "url": links.evaluation(run_id),
                          "qwen_score": report["qwen_score"],
                          "qwen_interval": report[
                              "qwen_paired_rack_bootstrap_95_interval"],
                          "qwen_wins": report["qwen_wins"],
                          "external_wins": report["external_wins"],
                          "draws": report["draws"]}, indent=2))
        return
    require(args.paid, "Cloud upload or evaluation requires --paid")
    checked_models(client)
    projection_now = projection(stage, state, by_run)
    require(projection_now <= EVAL_CAP[stage],
            "Padded external model projection exceeds stage cap")
    if args.command.startswith("upload-"):
        with tempfile.TemporaryDirectory(prefix=f"v19-external-{stage}-") as directory:
            runtime = stage_runtime(directory, stage=stage)
            runtime_sha = runtime_digest(runtime)
            require(record.get("runtime_sha256", runtime_sha) == runtime_sha,
                    "External upload runtime changed")
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                operation = start_push(
                    client, build_spec(stage, deployment_id, identity["checkpoint_id"]),
                    agent_id=PROJECT_ID, root=runtime, build_images=True,
                    idempotency_key=key(stage, "upload", identity["checkpoint_id"]))
                record["operation_id"] = operation.id
                record["runtime_sha256"] = runtime_sha
                save_state(state)
            result = operation.result(timeout=45 * 60)
            record["bench_id"] = result.status.bench_id
            _mapping, cloud_hash = task_map(
                client, record["bench_id"], stage, deployment_id,
                identity["checkpoint_id"])
            require(record.get("runtime_content_hash", cloud_hash) == cloud_hash,
                    "External cloud runtime changed")
            record["runtime_content_hash"] = cloud_hash
            save_state(state)
        print(json.dumps({"bench_id": record["bench_id"],
                          "url": links.spec(PROJECT_ID, record["bench_id"]),
                          "runtime_sha256": runtime_sha,
                          "cloud_runtime_content_hash": cloud_hash,
                          "projection_credits": str(projection_now)}, indent=2))
        return
    require(args.command.startswith("eval-") and args.model in MODELS,
            "Choose --model claude or gpt for one detached evaluation")
    require(record.get("bench_id") and record.get("runtime_content_hash"),
            "Upload the sealed external stage spec first")
    _mapping, cloud_hash = task_map(client, record["bench_id"], stage,
                                    deployment_id, identity["checkpoint_id"])
    require(cloud_hash == record["runtime_content_hash"],
            "External cloud runtime changed before evaluation")
    evals = record.setdefault("evals", {})
    if not evals.get(args.model):
        receipt = client.evals.create(
            bench_id=record["bench_id"], base_model_slug=MODELS[args.model],
            task_split="test", options=OPTIONS,
            display_name=f"V19 {stage} {args.model} vs selected Qwen",
            idempotency_key=key(stage, f"eval/{args.model}",
                                identity["checkpoint_id"]))
        evals[args.model] = receipt.eval_run_id
        save_state(state)
    print(json.dumps({"eval_id": evals[args.model],
                      "url": links.evaluation(evals[args.model]),
                      "model": MODELS[args.model],
                      "projection_credits": str(projection_now),
                      "posted_bills": {k: str(v) for k, v in bills.items()}}, indent=2))


if __name__ == "__main__":
    main()
