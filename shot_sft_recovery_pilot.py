"""Cost-gated 20-update SFT pilot after the verified one-update recovery probe.

The source remains the playable step-49 checkpoint. Validation is disabled
because the separate zero-step validation-only run failed internally. This
launcher cannot promote a checkpoint; independent shot and full-game gates
must decide whether the new model is useful.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from trajectory.lib.platform_links import PlatformLinks

import shot_sft_recovery_probe as probe


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-shot-sft-recovery-pilot-state.json"
RECOVERY_RUN = "trn_89153fcc3a654f4dbbd2a750fe8eaa8e"
STEPS = 20
BATCH = 4
PILOT_ALLOWANCE_USD = 75.0
OPTIONS = {
    "num_steps": STEPS,
    "batch_size": BATCH,
    "max_tokens_per_turn": 4096,
    "val_enabled": False,
    "learning_rate": 5e-6,
}


def request() -> dict:
    source = probe.request()
    return {
        "version": "shot-sft-recovery-pilot-v1",
        "source": source,
        "recovery_probe_run_id": RECOVERY_RUN,
        "model": probe.MODEL,
        "dataset_id": probe.DATASET,
        "parent_checkpoint_id": probe.PARENT_CHECKPOINT,
        "options": OPTIONS,
        "promotion": "none; independent paired full-game win gate required",
    }


def estimate() -> dict:
    allocated = probe.CONTEXT_TOKENS_PER_EXAMPLE * BATCH * STEPS
    dollars = allocated * probe.TRAIN_USD_PER_M_TOKENS / 1_000_000
    probe.require(dollars <= PILOT_ALLOWANCE_USD,
                  "20-update model-context allocation exceeds pilot allowance")
    return {
        "allocated_train_tokens": allocated,
        "estimated_train_usd": round(dollars, 4),
        "pilot_allowance_usd": PILOT_ALLOWANCE_USD,
        "validation_enabled": False,
        "heldout_passes": 0,
    }


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load_state(plan: dict) -> dict:
    fingerprint = probe.fingerprint(plan)
    key = probe.idempotency_key({"pilot": plan})
    if STATE.exists():
        saved = json.loads(STATE.read_text())
        probe.require(saved.get("request") == plan and
                      saved.get("request_hash") == fingerprint and
                      saved.get("idempotency_key") == key,
                      "Saved pilot receipt belongs to another request")
        return saved
    return {"request": plan, "request_hash": fingerprint,
            "idempotency_key": key, "run_id": None}


def save_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def verify_live_options(client) -> None:
    catalog = client.sft.list_options(base_model_slug=probe.MODEL)
    entries = [item for item in catalog.models
               if item.base_model_slug == probe.MODEL]
    probe.require(len(entries) == 1, "Pinned Qwen model is unavailable for SFT")
    for name, value in OPTIONS.items():
        bound = entries[0].options.get(name)
        probe.require(bound is not None and
                      (bound.min is None or value >= bound.min) and
                      (bound.max is None or value <= bound.max),
                      f"SFT option {name}={value} is outside live bounds")


def cost_gate(client) -> dict:
    cost = estimate()
    posted = probe.posted_cost_usd(client)
    probe.require(posted >= probe.MIN_POSTED_USD,
                  "Posted billing fell below the historical floor")
    reserves = (probe.UNSETTLED_RESERVE_USD +
                probe.FUTURE_EVAL_RESERVE_USD +
                probe.RETAINED_MARGIN_USD)
    headroom = probe.STARTING_CREDITS_USD - posted - reserves
    probe.require(headroom >= PILOT_ALLOWANCE_USD,
                  f"Pilot budget gate failed: ${headroom:.2f} headroom "
                  f"is less than ${PILOT_ALLOWANCE_USD:.2f} allowance")
    return {**cost, "posted_cost_usd": round(posted, 4),
            "arithmetic_headroom_after_reserves_usd": round(headroom, 4),
            "unsettled_reserve_usd": probe.UNSETTLED_RESERVE_USD,
            "future_evaluation_reserve_usd": probe.FUTURE_EVAL_RESERVE_USD,
            "retained_margin_usd": probe.RETAINED_MARGIN_USD,
            "verified_wallet_balance": False}


def verify_recovery(client) -> dict:
    receipt = json.loads(probe.STATE.read_text())
    probe.require(receipt.get("run_id") == RECOVERY_RUN and
                  receipt.get("request_hash") ==
                  probe.fingerprint(probe.request()),
                  "Recovery probe receipt differs from pinned run")
    status = probe.probe_status(client, RECOVERY_RUN)
    probe.require(status["recovery_probe_passed"],
                  "One-update SFT recovery probe has not proved a real optimizer update")
    return status


def verify_run(client, run_id: str):
    run = client.rl.runs.retrieve(run_id)
    options = run.options
    probe.require(run.training_run_id == run_id and
                  run.agent_id == probe.PROJECT and
                  run.base_model_slug == probe.MODEL and
                  run.parent_checkpoint_id == probe.PARENT_CHECKPOINT and
                  options.algorithm == "sft" and
                  options.dataset_id == probe.DATASET and
                  options.num_steps == STEPS and
                  options.batch_size == BATCH and
                  options.max_tokens_per_turn == 4096 and
                  options.val_enabled is False and
                  options.tokens_per_batch ==
                  probe.CONTEXT_TOKENS_PER_EXAMPLE * BATCH and
                  math.isclose(options.learning_rate, 5e-6,
                               rel_tol=0, abs_tol=1e-12),
                  "Submitted SFT pilot differs from pinned options or allocation")
    return run


def run_status(client, run_id: str) -> dict:
    run = verify_run(client, run_id)
    progress = client.rl.runs.progress(run_id)
    probe.require(progress.training_run_id == run_id and
                  progress.status == run.status,
                  "Pilot progress and run record disagree")
    metrics = list(client.sft.runs.list_step_metrics(run_id))
    final = next((checkpoint for checkpoint in client.rl.checkpoints.list(run_id)
                  if checkpoint.step_index == STEPS), None)
    final_metric = next((metric for metric in metrics if metric.step == STEPS), None)
    # A successful status and a final checkpoint alone can conceal missing
    # intermediate updates. Require one healthy committed metric per step.
    healthy_metrics = bool(
        len(metrics) == STEPS and
        {metric.step for metric in metrics} == set(range(1, STEPS + 1)) and
        all(metric.training_seconds > 0 and
            math.isfinite(metric.training_seconds) and
            metric.training_loss is not None and
            math.isfinite(metric.training_loss) and
            metric.learning_rate is not None and
            math.isfinite(metric.learning_rate) and
            metric.learning_rate > 0 for metric in metrics)
    )
    deployable = bool(final is not None and final.training_run_id == run_id and
                      final.base_model_slug == probe.MODEL and
                      final.is_deployable and
                      final.checkpoint_id != probe.PARENT_CHECKPOINT)
    result = {
        "run_id": run_id,
        "status": run.status,
        "run_url": PlatformLinks(probe.ORG).training(run_id),
        "completed_steps": progress.completed_steps,
        "committed_step_metrics": len(metrics),
        "all_step_metrics_valid": healthy_metrics,
        "step_20_metric": final_metric.model_dump(mode="json")
                          if final_metric else None,
        "step_20_checkpoint_id": final.checkpoint_id if final else None,
        "step_20_checkpoint_deployable": deployable,
        "pilot_training_verified": bool(run.status == "succeeded" and
                                         progress.completed_steps == STEPS and
                                         healthy_metrics and deployable),
        "promotion": "none; evaluate on heldout shots and paired full games",
    }
    if run.failure is not None:
        result["failure"] = run.failure.model_dump(mode="json")
    if run.status == "succeeded" and not result["pilot_training_verified"]:
        result["verification_error"] = (
            "Run reports success but lacks all 20 committed SFT updates "
            "and/or a distinct deployable step-20 checkpoint")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="plan",
                        choices=("plan", "preflight", "submit", "status"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    probe.require(args.execute == (args.phase == "submit"),
                  "Only submit --execute may create a cloud run")
    plan = request()
    if args.phase == "plan":
        print(json.dumps({"request": plan,
                          "request_hash": probe.fingerprint(plan),
                          "cost": estimate(), "network_calls": False,
                          "cloud_mutation": False}, indent=2, sort_keys=True))
        return
    with locked_state():
        saved = load_state(plan)
        client = probe.checked_client()
        if args.phase == "status":
            run_id = saved.get("run_id")
            print(json.dumps(run_status(client, run_id) if run_id else
                             {"run_id": None, "status": "not submitted"},
                             indent=2, sort_keys=True))
            return
        probe.verify_dataset_and_source(client)
        verify_live_options(client)
        recovery = verify_recovery(client)
        cost = cost_gate(client)
        if args.phase == "preflight":
            print(json.dumps({"preflight": "passed", "cost": cost,
                              "recovery_probe": recovery,
                              "cloud_mutation": False}, indent=2,
                             sort_keys=True))
            return
        run_id = saved.get("run_id")
        if run_id is None:
            response = client.sft.train(
                base_model_slug=probe.MODEL, dataset_id=probe.DATASET,
                parent_checkpoint_id=probe.PARENT_CHECKPOINT, options=OPTIONS,
                display_name="8-ball clean-shot SFT 20-update pilot",
                idempotency_key=saved["idempotency_key"])
            run_id = response.training_run_id
            saved["run_id"] = run_id
            save_state(saved)
        run = verify_run(client, run_id)
        print(json.dumps({"run_id": run_id, "status": run.status,
                          "run_url": PlatformLinks(probe.ORG).training(run_id),
                          "cost_gate": cost,
                          "idempotent_receipt": str(STATE)},
                         indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
