"""Verify and serve the v4 pilot winner on an isolated Trajectory test slug.

``check`` and ``status`` are read-only. ``deploy`` requires a fresh wallet
snapshot and creates at most one idempotent test deployment. This script never
promotes a production model or changes the existing playable step-49 server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import MODEL, ORG, checked_client, posted_costs
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from hybrid_checkpoint_gate_v14_run import PILOT_ID, REPORT, STATE as GATE_STATE
from hybrid_external_match_v15_run import (PILOT_STEP10_CHECKPOINT_ID,
                                           protected_holds, require_completed_v14,
                                           require_reconciled_wallet)


STATE = Path(__file__).with_name(".trajectory-hybrid-pilot-trial-deploy-state.json")
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
REQUEST_KIND = "hybrid-pilot-v14-isolated-trial-v1"


@dataclass(frozen=True)
class VerifiedPilot:
    checkpoint_id: str
    step_index: int
    eval_id: str
    report_sha256: str
    wins: int
    losses: int


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify(client, by_run: dict) -> VerifiedPilot:
    run = client.rl.runs.retrieve(PILOT_ID)
    progress = client.rl.runs.progress(PILOT_ID)
    checkpoint = client.rl.checkpoints.retrieve(PILOT_ID, step_index=10)
    require(run.status == "succeeded" and run.training_run_id == PILOT_ID and
            run.agent_id == PROJECT_ID and
            run.base_model_slug == MODEL and
            progress.completed_steps == 10 and progress.total_steps == 10 and
            checkpoint.checkpoint_id == PILOT_STEP10_CHECKPOINT_ID and
            checkpoint.training_run_id == PILOT_ID and
            checkpoint.step_index == 10 and
            checkpoint.base_model_slug == MODEL and
            checkpoint.is_deployable,
            "Pilot step-10 weights are not a completed deployable Qwen checkpoint")
    eval_id = require_completed_v14(client, by_run)
    saved = json.loads(GATE_STATE.read_text())
    raw = REPORT["confirm"].read_bytes()
    report = json.loads(raw)
    promo = report["promotion"]
    require(saved["reports"]["confirm"]["sha256"] == _hash(raw) and
            report["run_id"] == eval_id and
            report["candidate_checkpoint_id"] == checkpoint.checkpoint_id and
            promo["predeclared_checkpoint_promotion_gate"]["passed"] is True and
            promo["candidate_wins"] == 116 and promo["fixed_wins"] == 84 and
            promo["games"] == 200 and promo["draws"] == 0,
            "Pilot confirmation receipt changed or did not pass its frozen gate")
    return VerifiedPilot(checkpoint.checkpoint_id, checkpoint.step_index,
                         eval_id, _hash(raw), promo["candidate_wins"],
                         promo["fixed_wins"])


def _receipt(pilot: VerifiedPilot) -> dict:
    identity = {"kind": REQUEST_KIND, "organization": ORG,
                "project_id": PROJECT_ID, "training_run_id": PILOT_ID,
                "checkpoint_id": pilot.checkpoint_id,
                "checkpoint_step": pilot.step_index,
                "eval_id": pilot.eval_id,
                "report_sha256": pilot.report_sha256}
    key = _hash(json.dumps(identity, sort_keys=True,
                           separators=(",", ":")).encode())
    return {"identity": identity,
            "test_model_slug": "eight-ball-pilot-" + key[:12],
            "idempotency_key": str(uuid5(NAMESPACE_URL, REQUEST_KIND + ":" + key))}


def _read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def _write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def _verify_deployment(deployment, receipt: dict) -> None:
    identity = receipt["identity"]
    require(identity.get("kind") == REQUEST_KIND and
            identity.get("organization") == ORG and
            identity.get("project_id") == PROJECT_ID and
            identity.get("training_run_id") == PILOT_ID and
            identity.get("checkpoint_id") == PILOT_STEP10_CHECKPOINT_ID and
            identity.get("checkpoint_step") == 10 and
            deployment.agent_id == identity["project_id"] and
            deployment.checkpoint_id == identity["checkpoint_id"] and
            deployment.checkpoint_step == identity["checkpoint_step"] and
            deployment.base_model_slug == MODEL and
            deployment.test_model_slug == receipt["test_model_slug"] and
            deployment.role == "test" and deployment.is_active is False and
            deployment.status in {"PENDING", "DEPLOYING", "DEPLOYED"},
            "Trial deployment differs from the evaluated pilot checkpoint")


def deploy(client, pilot: VerifiedPilot, by_run: dict,
           wallet_balance: str, wallet_checked_at: str) -> tuple[str, str, dict]:
    require(pilot.checkpoint_id == PILOT_STEP10_CHECKPOINT_ID and
            pilot.step_index == 10,
            "Trial requires the exact evaluated pilot step-10 checkpoint")
    wallet = fresh_wallet(wallet_balance, wallet_checked_at)
    # The 31-credit external comparison hold includes trial deployment and
    # inference. No run ledger amount is subtracted from the wallet again.
    holds = protected_holds(by_run,
                            {"posted_full_evaluations_credits": "0",
                             "posted_diagnostics_credits": "0"})
    require_reconciled_wallet(wallet, wallet_checked_at, holds)
    require(wallet >= amount(holds["total_forward_holds_credits"]),
            "Fresh wallet cannot cover the trial, pending gates, and margin")
    expected = _receipt(pilot)
    saved = _read_state()
    require(not saved or all(saved.get(key) == value for key, value in
                             expected.items()),
            "Existing pilot trial receipt belongs to different weights")
    if not saved:
        saved = expected
        _write_state(saved)  # Persist retry identity before the cloud call.
    if saved.get("deployment_id"):
        deployment = client.deployments.retrieve(saved["deployment_id"])
        _verify_deployment(deployment, expected)
        require(deployment.deployment_id == saved["deployment_id"],
                "Stored trial deployment ID changed")
        return deployment.deployment_id, deployment.status, holds
    created = client.deployments.create(
        checkpoint_id=pilot.checkpoint_id,
        test_model_slug=expected["test_model_slug"],
        agent_id=PROJECT_ID,
        idempotency_key=expected["idempotency_key"],
    )
    require(created.deployment_id, "Trial deployment returned no ID")
    deployment = client.deployments.retrieve(created.deployment_id)
    _verify_deployment(deployment, expected)
    require(deployment.deployment_id == created.deployment_id,
            "Trial deployment receipt did not resolve to its created ID")
    saved["deployment_id"] = deployment.deployment_id
    _write_state(saved)
    return deployment.deployment_id, deployment.status, holds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "deploy", "status"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at")
    args = parser.parse_args()
    client = checked_client()
    links = PlatformLinks(ORG)
    if args.command == "status":
        saved = _read_state()
        if not saved.get("deployment_id"):
            print(json.dumps({"trial_deployment": None}, indent=2))
            return
        deployment = client.deployments.retrieve(saved["deployment_id"])
        _verify_deployment(deployment, saved)
        require(deployment.deployment_id == saved["deployment_id"],
                "Stored trial deployment ID changed")
        print(json.dumps({"trial_deployment": deployment.deployment_id,
                          "status": deployment.status,
                          "ready_for_local_trial": deployment.status == "DEPLOYED",
                          "checkpoint_id": deployment.checkpoint_id,
                          "test_model_slug": deployment.test_model_slug,
                          "link": links.deployment(deployment.deployment_id)},
                         indent=2))
        return
    _total, by_run = posted_costs(client)
    pilot = verify(client, by_run)
    print(json.dumps({"verified_pilot_checkpoint": pilot.checkpoint_id,
                      "step": pilot.step_index, "gate_eval_id": pilot.eval_id,
                      "gate_report_sha256": pilot.report_sha256,
                      "game_record": f"{pilot.wins}-{pilot.losses}"}, indent=2))
    if args.command == "check":
        return
    require(args.wallet_balance is not None and args.wallet_checked_at,
            "Deploy requires a fresh wallet balance and UTC timestamp")
    deployment_id, deployment_status, holds = deploy(
        client, pilot, by_run, args.wallet_balance, args.wallet_checked_at)
    print(json.dumps({"deployment_id": deployment_id,
                      "status": deployment_status,
                      "ready_for_local_trial": deployment_status == "DEPLOYED",
                      "deployment_link": links.deployment(deployment_id),
                      "protected_holds": holds}, indent=2))


if __name__ == "__main__":
    main()
