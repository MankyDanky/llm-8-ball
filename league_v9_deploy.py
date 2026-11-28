"""Verify a v9 full-game checkpoint and optionally create its test deployment.

Examples:
    uv run python league_v9_deploy.py check --training-id trn_... \
        --checkpoint-id cpt_... --eval-id evr_... --bench-id bm_...
    uv run python league_v9_deploy.py deploy --training-id trn_... \
        --checkpoint-id cpt_... --eval-id evr_... --bench-id bm_...
    uv run python league_v9_deploy.py status

Only ``deploy`` creates a resource. It uses a stable test slug and API
idempotency key; this helper never promotes a production model.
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

from league_v9_report import MODEL, project_id, read_run
from league_v9_run import checked_client, read_state


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-league-v9-deploy-state.json"
REQUEST_KIND = "league-v9-test-deploy-v2"
LEGACY_KIND = "league-v9-test-deploy"


@dataclass(frozen=True)
class VerifiedCheckpoint:
    training_id: str
    eval_id: str
    bench_id: str
    project_id: str
    checkpoint_id: str
    step_index: int
    base_model_slug: str
    mean_reward: float
    wins: int
    draws: int
    losses: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_checkpoint(client, *, training_id: str, checkpoint_id: str,
                      eval_id: str, bench_id: str, workers: int = 8
                      ) -> VerifiedCheckpoint:
    """Require the exact lineage and a fully audited native v9 test run."""
    _require(workers > 0, "workers must be positive")
    _require(all((training_id, checkpoint_id, eval_id, bench_id)),
             "training, checkpoint, evaluation, and spec IDs are required")
    _require(bench_id in set(read_state().get("specs", {}).values()),
             f"Spec {bench_id} is not a locally recorded v9 spec")
    project = project_id(client)
    training = client.rl.runs.retrieve(training_id)
    _require(training.agent_id == project and training.bench_id == bench_id and
             training.base_model_slug == MODEL,
             f"Training {training_id} differs in project, spec, or Qwen model")
    _require(training.status in {"running", "succeeded", "cancelled"},
             f"Training {training_id} has unusable status {training.status}")
    matches = [item for item in client.rl.checkpoints.list(training_id)
               if item.checkpoint_id == checkpoint_id]
    _require(len(matches) == 1,
             f"Checkpoint {checkpoint_id} is not unique in training {training_id}")
    checkpoint = matches[0]
    _require(checkpoint.training_run_id == training_id and
             checkpoint.base_model_slug == MODEL and checkpoint.is_deployable and
             type(checkpoint.step_index) is int and checkpoint.step_index >= 0,
             f"Checkpoint {checkpoint_id} has wrong lineage or no deployable weights")
    exact = client.rl.checkpoints.retrieve(
        training_id, step_index=checkpoint.step_index,
    )
    _require(exact.checkpoint_id == checkpoint_id and
             exact.training_run_id == training_id and
             exact.base_model_slug == MODEL and exact.is_deployable,
             f"Step {checkpoint.step_index} does not resolve to {checkpoint_id}")

    evaluation = client.evals.runs.retrieve(eval_id)
    _require(evaluation.training_run_id == training_id and
             evaluation.parent_checkpoint_id == checkpoint_id and
             evaluation.step == checkpoint.step_index and
             evaluation.deployment_id is None,
             f"Evaluation {eval_id} is not the direct checkpoint evaluation")
    audited = read_run(
        client, eval_id, expected_bench_id=bench_id,
        expected_checkpoint_id=checkpoint_id,
        expected_source_training_id=training_id,
        expected_project_id=project, expected_model=MODEL, workers=workers,
    )
    summary = audited.summary
    _require(summary["games"] == 80 and summary["racks"] == 40,
             f"Evaluation {eval_id} lacks the complete paired v9 test split")
    return VerifiedCheckpoint(
        training_id, eval_id, bench_id, project, checkpoint_id,
        checkpoint.step_index, MODEL, summary["mean_reward"],
        summary["wins"], summary["draws"], summary["losses"],
    )


def _request(verified: VerifiedCheckpoint) -> dict:
    return {
        "kind": REQUEST_KIND, "training_id": verified.training_id,
        "eval_id": verified.eval_id, "bench_id": verified.bench_id,
        "project_id": verified.project_id,
        "checkpoint_id": verified.checkpoint_id,
        "step_index": verified.step_index,
        "base_model_slug": verified.base_model_slug,
    }


def _request_key(request: dict) -> str:
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _receipt_fields(request: dict) -> dict:
    key = _request_key(request)
    kind = request.get("kind")
    if kind == REQUEST_KIND:
        slug = "eight-ball-v9-" + key[:12]
        _require(len(slug) <= 32, "Test model slug exceeds Trajectory's 32-character limit")
    elif kind == LEGACY_KIND:
        # Preserve validation of the rejected, reserved request in local status.
        slug = "eight-ball-league-v9-" + key[:12]
    else:
        raise RuntimeError(f"Unknown deployment request kind {kind!r}")
    return {
        "request": request,
        "test_model_slug": slug,
        "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-league-v9-test-deploy:" + key)),
    }


def _read_deploy_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"deployments": {}}


def _write_deploy_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def _validate_deployment(deployment, receipt: dict) -> None:
    request = receipt["request"]
    _require(
        deployment.agent_id == request["project_id"] and
        deployment.checkpoint_id == request["checkpoint_id"] and
        deployment.checkpoint_step == request["step_index"] and
        deployment.base_model_slug == request["base_model_slug"] and
        deployment.test_model_slug == receipt["test_model_slug"] and
        deployment.role == "test" and deployment.is_active is False,
        f"Deployment {deployment.deployment_id} differs from the isolated test request",
    )


def deploy(client, verified: VerifiedCheckpoint) -> str:
    """Create once, or recover the same test deployment after interruption."""
    request = _request(verified)
    key = _request_key(request)
    expected = _receipt_fields(request)
    state = _read_deploy_state()
    entries = state.setdefault("deployments", {})
    saved = entries.get(key)
    if saved is None:
        saved = expected
        entries[key] = saved
        _write_deploy_state(state)  # Reserve the retry key before the cloud call.
    else:
        _require(all(saved.get(name) == value for name, value in expected.items()),
                 "Saved deployment request differs from the verified checkpoint")
    if saved.get("deployment_id"):
        deployment = client.deployments.retrieve(saved["deployment_id"])
        _validate_deployment(deployment, saved)
        return deployment.deployment_id

    created = client.deployments.create(
        checkpoint_id=verified.checkpoint_id,
        test_model_slug=saved["test_model_slug"],
        agent_id=verified.project_id,
        idempotency_key=saved["idempotency_key"],
    )
    _require(isinstance(created.deployment_id, str) and created.deployment_id,
             "Deployment API returned no deployment ID")
    deployment = client.deployments.retrieve(created.deployment_id)
    _validate_deployment(deployment, saved)
    state = _read_deploy_state()
    state["deployments"][key]["deployment_id"] = deployment.deployment_id
    _write_deploy_state(state)
    return deployment.deployment_id


def status(client, links: PlatformLinks) -> None:
    entries = _read_deploy_state().get("deployments", {})
    if not entries:
        print("No v9 test deployments recorded.")
        return
    for key, receipt in entries.items():
        _require(_request_key(receipt["request"]) == key and
                 all(receipt.get(name) == value for name, value in
                     _receipt_fields(receipt["request"]).items()),
                 "Saved deployment receipt has an invalid request or retry key")
        deployment_id = receipt.get("deployment_id")
        if not deployment_id:
            label = ("Abandoned invalid-slug request:" if
                     receipt["request"]["kind"] == LEGACY_KIND else
                     "Reserved test deployment:")
            print(label, receipt["request"]["checkpoint_id"],
                  receipt["test_model_slug"])
            continue
        deployment = client.deployments.retrieve(deployment_id)
        _validate_deployment(deployment, receipt)
        print("Test deployment:", deployment_id, deployment.status,
              links.deployment(deployment_id))
        print("  checkpoint:", receipt["request"]["checkpoint_id"],
              "evaluation:", receipt["request"]["eval_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "deploy", "status"))
    parser.add_argument("--training-id")
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--eval-id")
    parser.add_argument("--bench-id")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command != "status" and not all((args.training_id, args.checkpoint_id,
                                             args.eval_id, args.bench_id)):
        parser.error("check and deploy require training, checkpoint, eval, and bench IDs")
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        status(client, links)
        return
    verified = verify_checkpoint(
        client, training_id=args.training_id,
        checkpoint_id=args.checkpoint_id, eval_id=args.eval_id,
        bench_id=args.bench_id, workers=args.workers,
    )
    print("Verified Qwen checkpoint:", verified.checkpoint_id,
          "step", verified.step_index)
    print("Training:", verified.training_id, links.training(verified.training_id))
    print("Native v9 evaluation:", verified.eval_id,
          f"80/80 ENV_DONE; {verified.wins} W / {verified.draws} D / {verified.losses} L;",
          "mean reward", verified.mean_reward, links.evaluation(verified.eval_id))
    if args.command == "deploy":
        deployment_id = deploy(client, verified)
        print("Test deployment:", deployment_id, links.deployment(deployment_id))


if __name__ == "__main__":
    main()
