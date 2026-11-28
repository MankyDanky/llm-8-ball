"""Verify and serve an evaluated v3/v4 Qwen checkpoint on a test model slug.

Examples:
    .venv/bin/python physics_v3_deploy.py check --training-id trn_... --eval-id evr_...
    .venv/bin/python physics_v3_deploy.py deploy --training-id trn_... --eval-id evr_...
    .venv/bin/python physics_v3_deploy.py status

`deploy` creates only a test deployment. It does not promote a production slug.
The evaluation must be a complete, zero-failure 300-task v3/v4 test evaluation of
the exact checkpoint selected for serving. A stable API idempotency key lets a
retry recover a deployment after a local interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib.platform_links import PlatformLinks

from physics_v3_run import ORG_KEY, TRAINABLE_QWEN, checked_client, read_state


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-physics-v3-deploy-state.json"
V4_STATE = ROOT / ".trajectory-physics-v4-state.json"
EXPECTED_TEST_TASKS = 300
REWARD_COMPONENT = "v3_shot_reward"


@dataclass(frozen=True)
class VerifiedCheckpoint:
    training_id: str
    eval_id: str
    bench_id: str
    checkpoint_id: str
    step_index: int
    base_model_slug: str
    reward_mean: float


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _read_deploy_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"deployments": {}}


def _write_deploy_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def _known_pool_specs() -> set[str]:
    """Accept only specs this workspace's v3 or v4 uploader recorded."""
    bench_ids = set(read_state().get("specs", {}).values())
    if V4_STATE.exists():
        bench_ids.update(json.loads(V4_STATE.read_text()).get("specs", {}).values())
    return bench_ids


def _validate_trajectory(client, reward) -> None:
    trace = client.trajectories.retrieve(
        reward.trajectory_id, include_reward_components=True)
    _require(trace.termination_reason == "ENV_DONE",
             f"Trajectory {reward.trajectory_id} ended {trace.termination_reason}, not ENV_DONE")
    components = [component for component in trace.reward_components or []
                  if component.name == REWARD_COMPONENT]
    _require(len(components) == 1,
             f"Trajectory {reward.trajectory_id} has {len(components)} v3 reward components")
    _require(math.isclose(components[0].value, reward.reward, abs_tol=1e-6),
             f"Trajectory {reward.trajectory_id} native v3 reward differs from eval reward")


def verify_checkpoint(client, training_id: str, eval_id: str,
                      *, workers: int = 8) -> VerifiedCheckpoint:
    """Fail closed unless a committed v3/v4 checkpoint has a complete test eval."""
    _require(workers >= 1, "workers must be positive")
    training = client.rl.runs.retrieve(training_id)
    _require(training.status in {"running", "succeeded"},
             f"Training {training_id} is {training.status}, not running or succeeded")
    _require(training.base_model_slug in TRAINABLE_QWEN,
             f"Training {training_id} is not a supported Qwen model")
    _require(training.bench_id in _known_pool_specs(),
             f"Training {training_id} did not use a locally recorded v3 or v4 spec")

    evaluation = client.evals.runs.retrieve(eval_id)
    _require(evaluation.status == "completed",
             f"Evaluation {eval_id} is {evaluation.status}, not completed")
    _require(evaluation.bench_id == training.bench_id,
             f"Evaluation {eval_id} used a different spec")
    _require(evaluation.agent_id == training.agent_id,
             f"Evaluation {eval_id} belongs to a different Trajectory project")
    _require(evaluation.deployment_id is None,
             f"Evaluation {eval_id} evaluated a deployment, not a checkpoint")
    _require(evaluation.training_run_id in {None, training_id},
             f"Evaluation {eval_id} points to another training run")
    _require(evaluation.base_model_slug == training.base_model_slug,
             f"Evaluation {eval_id} used another base model")
    _require(bool(evaluation.parent_checkpoint_id),
             f"Evaluation {eval_id} does not identify a checkpoint")
    selection = evaluation.task_selection
    _require(selection is not None and selection.split == "test",
             f"Evaluation {eval_id} is not an explicit held-out test selection")
    _require(selection.available_task_count == EXPECTED_TEST_TASKS and
             selection.selected_task_count == EXPECTED_TEST_TASKS,
             f"Evaluation {eval_id} did not select all {EXPECTED_TEST_TASKS} held-out tasks")
    _require(evaluation.total_rollouts == EXPECTED_TEST_TASKS,
             f"Evaluation {eval_id} did not schedule exactly {EXPECTED_TEST_TASKS} shots")
    _require(evaluation.reward_mean is not None and math.isfinite(evaluation.reward_mean),
             f"Evaluation {eval_id} has no finite completed mean")

    checkpoints = [checkpoint for checkpoint in client.rl.checkpoints.list(training_id)
                   if checkpoint.checkpoint_id == evaluation.parent_checkpoint_id]
    _require(len(checkpoints) == 1,
             f"Evaluated checkpoint {evaluation.parent_checkpoint_id} is not unique in {training_id}")
    checkpoint = checkpoints[0]
    _require(checkpoint.is_deployable,
             f"Evaluated checkpoint {checkpoint.checkpoint_id} has no deployable weights")
    _require(checkpoint.base_model_slug == training.base_model_slug and
             checkpoint.training_run_id == training_id,
             "Evaluated checkpoint has a different model or training run")
    if evaluation.step is not None:
        _require(evaluation.step == checkpoint.step_index,
                 f"Evaluation {eval_id} recorded a different checkpoint step")
    exact = client.rl.checkpoints.retrieve(training_id, step_index=checkpoint.step_index)
    _require(exact.checkpoint_id == checkpoint.checkpoint_id and exact.is_deployable,
             "Saved checkpoint step no longer matches the evaluated deployable weights")

    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    _require(progress.status == "completed" and progress.total_rollouts == EXPECTED_TEST_TASKS
             and progress.remaining_rollouts == 0,
             f"Evaluation {eval_id} has incomplete rollout progress")
    _require(live is not None and live.scored_rollouts == EXPECTED_TEST_TASKS
             and live.failed_rollouts == 0 and live.cancelled_rollouts == 0,
             f"Evaluation {eval_id} is not {EXPECTED_TEST_TASKS}/{EXPECTED_TEST_TASKS} scored with zero failures")
    _require(progress.terminal_rollouts == EXPECTED_TEST_TASKS,
             f"Evaluation {eval_id} had extra terminal attempts or missing endings")

    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id))
    _require(len(rewards) == EXPECTED_TEST_TASKS,
             f"Evaluation {eval_id} has {len(rewards)} reward records, expected {EXPECTED_TEST_TASKS}")
    _require(len({reward.task_id for reward in rewards}) == EXPECTED_TEST_TASKS and
             all(reward.task_id for reward in rewards),
             f"Evaluation {eval_id} does not cover {EXPECTED_TEST_TASKS} distinct task IDs")
    _require(len({reward.trajectory_id for reward in rewards}) == EXPECTED_TEST_TASKS,
             f"Evaluation {eval_id} has repeated trajectory IDs")
    _require(all(math.isfinite(reward.reward) and 0 <= reward.reward <= 1
                 for reward in rewards),
             f"Evaluation {eval_id} has an invalid reward")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda reward: _validate_trajectory(client, reward), rewards))

    return VerifiedCheckpoint(training_id, eval_id, training.bench_id,
                              checkpoint.checkpoint_id, checkpoint.step_index,
                              checkpoint.base_model_slug, evaluation.reward_mean)


def _request_key(verified: VerifiedCheckpoint) -> str:
    return hashlib.sha256(json.dumps({
        "kind": "v3-test-deploy", "training_id": verified.training_id,
        "eval_id": verified.eval_id, "checkpoint_id": verified.checkpoint_id,
    }, sort_keys=True).encode()).hexdigest()


def _test_slug(verified: VerifiedCheckpoint) -> str:
    return "eight-ball-v3-" + _request_key(verified)[:12]


def _validate_deployment(deployment, verified: VerifiedCheckpoint, slug: str) -> None:
    _require(deployment.checkpoint_id == verified.checkpoint_id and
             deployment.checkpoint_step == verified.step_index and
             deployment.base_model_slug == verified.base_model_slug and
             deployment.test_model_slug == slug,
             f"Deployment {deployment.deployment_id} does not serve the evaluated checkpoint")
    _require(deployment.role == "test" and not deployment.is_active,
             f"Deployment {deployment.deployment_id} is not an isolated test deployment")


def deploy(client, links: PlatformLinks, verified: VerifiedCheckpoint) -> str:
    key = _request_key(verified)
    slug = _test_slug(verified)
    data = _read_deploy_state()
    saved = data.setdefault("deployments", {}).get(key)
    if saved:
        _require(saved["checkpoint_id"] == verified.checkpoint_id and
                 saved["eval_id"] == verified.eval_id and saved["slug"] == slug,
                 "Saved deployment request does not match this checkpoint evaluation")
        if saved.get("deployment_id"):
            deployment = client.deployments.retrieve(saved["deployment_id"])
            _validate_deployment(deployment, verified, slug)
            print("Existing test deployment:", deployment.deployment_id,
                  deployment.status, links.deployment(deployment.deployment_id))
            print("Test model slug:", deployment.test_model_slug)
            return deployment.deployment_id
    else:
        saved = {
            "training_id": verified.training_id, "eval_id": verified.eval_id,
            "bench_id": verified.bench_id, "checkpoint_id": verified.checkpoint_id,
            "step_index": verified.step_index, "base_model_slug": verified.base_model_slug,
            "slug": slug, "idempotency_key": str(uuid5(NAMESPACE_URL, "pool-v3-deploy:" + key)),
        }
        data["deployments"][key] = saved
        _write_deploy_state(data)
    receipt = client.deployments.create(
        checkpoint_id=verified.checkpoint_id, test_model_slug=slug,
        idempotency_key=saved["idempotency_key"],
    )
    data = _read_deploy_state()
    data["deployments"][key]["deployment_id"] = receipt.deployment_id
    _write_deploy_state(data)
    print("Test deployment submitted:", receipt.deployment_id,
          links.deployment(receipt.deployment_id))
    print("Test model slug:", slug)
    return receipt.deployment_id


def status(client, links: PlatformLinks) -> None:
    entries = _read_deploy_state().get("deployments", {})
    if not entries:
        print("No v3 test deployments recorded.")
        return
    for saved in entries.values():
        deployment_id = saved.get("deployment_id")
        if not deployment_id:
            print("Deployment request reserved:", saved["checkpoint_id"],
                  "slug", saved["slug"])
            continue
        deployment = client.deployments.retrieve(deployment_id)
        _require(deployment.checkpoint_id == saved["checkpoint_id"] and
                 deployment.test_model_slug == saved["slug"],
                 f"Deployment {deployment_id} differs from its saved request")
        print("Test deployment:", deployment_id, deployment.status,
              links.deployment(deployment_id))
        print("  model slug:", deployment.test_model_slug,
              "checkpoint:", deployment.checkpoint_id,
              "step:", deployment.checkpoint_step)
        print("  evaluation:", saved["eval_id"], links.evaluation(saved["eval_id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "deploy", "status"))
    parser.add_argument("--training-id", help="Active or successful v3/v4 Qwen training run ID")
    parser.add_argument("--eval-id", help="Full 300-task test evaluation of that exact checkpoint")
    parser.add_argument("--workers", type=int, default=8,
                        help="Concurrent read-only trajectory checks (default: 8)")
    args = parser.parse_args()
    if args.command != "status" and (not args.training_id or not args.eval_id):
        parser.error("check and deploy require --training-id and --eval-id")
    client = checked_client()
    links = PlatformLinks.from_client(client)
    if args.command == "status":
        status(client, links)
        return
    verified = verify_checkpoint(client, args.training_id, args.eval_id,
                                 workers=args.workers)
    print("Verified Qwen checkpoint:", verified.checkpoint_id,
          "step", verified.step_index, "base", verified.base_model_slug)
    print("Training:", verified.training_id, links.training(verified.training_id))
    print("Held-out evaluation:", verified.eval_id, "300/300, zero failures, mean",
          verified.reward_mean, links.evaluation(verified.eval_id))
    if args.command == "deploy":
        deploy(client, links, verified)


if __name__ == "__main__":
    main()
