"""Cost-gated 20-step batch-1 SFT fallback for a terminal batch-4 pilot.

The batch-4 pilot must be failed or cancelled before submission. A succeeded
batch-4 pilot is blocked unless ``--allow-after-success`` records an explicit
decision to try the fallback anyway. Pending or running batch-4 work is always
blocked. A suspected stall must be documented and the old run allowed to reach
a terminal state before submitting this fallback.

``plan`` has no network calls; ``preflight`` and ``status`` are read-only.
Only ``submit --execute`` can create a cloud run. This launcher never promotes
a checkpoint.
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

import shot_sft_recovery_pilot as batch4
import shot_sft_recovery_probe as probe


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-shot-sft-batch1-fallback-state.json"
BATCH4_RUN = "trn_b67337193e3a422386ecfb11995e4257"
STEPS = 20
BATCH = 1
ALLOWANCE_USD = 20.0
UNPOSTED_BATCH4_RESERVE_USD = 75.0
OPTIONS = {
    "num_steps": STEPS,
    "batch_size": BATCH,
    "max_tokens_per_turn": 4096,
    "val_enabled": False,
    "learning_rate": 5e-6,
}


def request() -> dict:
    prior = batch4.request()
    receipt = json.loads(batch4.STATE.read_text())
    probe.require(receipt.get("request") == prior and
                  receipt.get("request_hash") == probe.fingerprint(prior) and
                  receipt.get("run_id") == BATCH4_RUN,
                  "Batch-4 receipt differs from the pinned prior run")
    return {
        "version": "shot-sft-batch1-fallback-v1",
        "batch4_run_id": BATCH4_RUN,
        "batch4_request_hash": probe.fingerprint(prior),
        "dataset_id": probe.DATASET,
        "parent_checkpoint_id": probe.PARENT_CHECKPOINT,
        "model": probe.MODEL,
        "options": OPTIONS,
        "promotion": "none; heldout shot and paired full-game gates required",
    }


def estimate() -> dict:
    tokens = probe.CONTEXT_TOKENS_PER_EXAMPLE * BATCH * STEPS
    usd = tokens * probe.TRAIN_USD_PER_M_TOKENS / 1_000_000
    probe.require(usd <= ALLOWANCE_USD,
                  "Batch-1 token allocation exceeds fallback allowance")
    return {"allocated_train_tokens": tokens,
            "estimated_train_usd": round(usd, 4),
            "fallback_allowance_usd": ALLOWANCE_USD,
            "validation_enabled": False, "heldout_passes": 0}


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load_state(plan: dict) -> dict:
    digest = probe.fingerprint(plan)
    key = probe.idempotency_key({"batch1_fallback": plan})
    if STATE.exists():
        saved = json.loads(STATE.read_text())
        probe.require(saved.get("request") == plan and
                      saved.get("request_hash") == digest and
                      saved.get("idempotency_key") == key,
                      "Saved fallback receipt belongs to another request")
        return saved
    return {"request": plan, "request_hash": digest,
            "idempotency_key": key, "run_id": None}


def save_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def verify_live_options(client) -> None:
    catalog = client.sft.list_options(base_model_slug=probe.MODEL)
    matches = [entry for entry in catalog.models
               if entry.base_model_slug == probe.MODEL]
    probe.require(len(matches) == 1,
                  "Pinned Qwen model is unavailable for SFT")
    for name, value in OPTIONS.items():
        bound = matches[0].options.get(name)
        expected_type = ("boolean" if isinstance(value, bool) else
                         "integer" if isinstance(value, int) else "number")
        probe.require(bound is not None and bound.type == expected_type and
                      (bound.min is None or value >= bound.min) and
                      (bound.max is None or value <= bound.max),
                      f"SFT option {name}={value} is outside live bounds")
    models = [item for item in client.rl.list_models().items
              if item.base_model_slug == probe.MODEL]
    probe.require(len(models) == 1 and
                  models[0].max_context_tokens ==
                  probe.CONTEXT_TOKENS_PER_EXAMPLE,
                  "Live Qwen context differs from recorded token allocation")


def verify_batch4_terminal(client, *, allow_after_success: bool) -> dict:
    run = batch4.verify_run(client, BATCH4_RUN)
    progress = client.rl.runs.progress(BATCH4_RUN)
    probe.require(progress.training_run_id == BATCH4_RUN and
                  progress.status == run.status,
                  "Batch-4 run and progress records disagree")
    probe.require(run.status in {"failed", "cancelled", "succeeded"},
                  "Batch-4 pilot is still active; fallback submission is blocked")
    probe.require(run.status != "succeeded" or allow_after_success,
                  "Batch-4 pilot succeeded; explicit --allow-after-success required")
    return {"run_id": BATCH4_RUN, "status": run.status,
            "completed_steps": progress.completed_steps,
            "after_success_override": allow_after_success,
            "failure": run.failure.model_dump(mode="json")
                       if run.failure is not None else None}


def cost_gate(client) -> dict:
    cost = estimate()
    posted = probe.posted_cost_usd(client)
    probe.require(posted >= probe.MIN_POSTED_USD,
                  "Posted billing fell below the historical floor")
    reserves = (probe.UNSETTLED_RESERVE_USD +
                probe.FUTURE_EVAL_RESERVE_USD +
                probe.RETAINED_MARGIN_USD +
                UNPOSTED_BATCH4_RESERVE_USD)
    headroom = probe.STARTING_CREDITS_USD - posted - reserves
    probe.require(headroom >= ALLOWANCE_USD,
                  f"Fallback budget gate failed: ${headroom:.2f} headroom "
                  f"is less than ${ALLOWANCE_USD:.2f} allowance")
    return {**cost, "posted_cost_usd": round(posted, 4),
            "arithmetic_headroom_after_reserves_usd": round(headroom, 4),
            "existing_reserves_usd": probe.UNSETTLED_RESERVE_USD +
                                     probe.FUTURE_EVAL_RESERVE_USD +
                                     probe.RETAINED_MARGIN_USD,
            "additional_batch4_reserve_usd": UNPOSTED_BATCH4_RESERVE_USD,
            "verified_wallet_balance": False}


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
                  "Fallback run differs from pinned options or token allocation")
    return run


def run_status(client, run_id: str) -> dict:
    run = verify_run(client, run_id)
    progress = client.rl.runs.progress(run_id)
    probe.require(progress.training_run_id == run_id and
                  progress.status == run.status,
                  "Fallback progress and run record disagree")
    metrics = list(client.sft.runs.list_step_metrics(run_id))
    final_metric = next((metric for metric in metrics if metric.step == STEPS), None)
    final = next((cp for cp in client.rl.checkpoints.list(run_id)
                  if cp.step_index == STEPS), None)
    valid_metrics = bool(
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
    passed = bool(run.status == "succeeded" and
                  progress.completed_steps == STEPS and
                  valid_metrics and deployable)
    result = {"run_id": run_id, "status": run.status,
              "run_url": PlatformLinks(probe.ORG).training(run_id),
              "completed_steps": progress.completed_steps,
              "committed_step_metrics": len(metrics),
              "all_step_metrics_valid": valid_metrics,
              "step_20_training_loss": final_metric.training_loss
                                       if final_metric else None,
              "step_20_learning_rate": final_metric.learning_rate
                                       if final_metric else None,
              "step_20_checkpoint_id": final.checkpoint_id if final else None,
              "step_20_checkpoint_deployable": deployable,
              "fallback_training_verified": passed,
              "promotion": "none; compare heldout shots and paired full games"}
    if run.failure is not None:
        result["failure"] = run.failure.model_dump(mode="json")
    if run.status == "succeeded" and not passed:
        result["verification_error"] = (
            "Run reports success but lacks all 20 committed SFT updates "
            "and/or a distinct deployable step-20 checkpoint")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="plan",
                        choices=("plan", "preflight", "submit", "status"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-after-success", action="store_true",
                        help="Explicit decision to launch after terminal batch-4 success")
    args = parser.parse_args()
    probe.require(args.execute == (args.phase == "submit"),
                  "Only submit --execute may create a cloud run")
    probe.require(not args.allow_after_success or
                  args.phase in {"preflight", "submit"},
                  "Success override only applies to preflight or submit")
    plan = request()
    if args.phase == "plan":
        print(json.dumps({"request": plan,
                          "request_hash": probe.fingerprint(plan),
                          "cost": estimate(), "network_calls": False,
                          "cloud_mutation": False,
                          "batch4_terminal_required": True},
                         indent=2, sort_keys=True))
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
        probe_status = batch4.verify_recovery(client)
        prior = verify_batch4_terminal(client,
                                       allow_after_success=args.allow_after_success)
        budget = cost_gate(client)
        if args.phase == "preflight":
            print(json.dumps({"preflight": "passed", "batch4": prior,
                              "recovery_probe": probe_status,
                              "budget": budget, "cloud_mutation": False},
                             indent=2, sort_keys=True))
            return
        saved["batch4_terminal_gate"] = prior
        save_state(saved)
        run_id = saved.get("run_id")
        if run_id is None:
            response = client.sft.train(
                base_model_slug=probe.MODEL, dataset_id=probe.DATASET,
                parent_checkpoint_id=probe.PARENT_CHECKPOINT,
                options=OPTIONS,
                display_name="8-ball clean-shot SFT 20-update batch-1 fallback",
                idempotency_key=saved["idempotency_key"])
            run_id = response.training_run_id
            saved["run_id"] = run_id
            save_state(saved)
        run = verify_run(client, run_id)
        print(json.dumps({"run_id": run_id, "status": run.status,
                          "run_url": PlatformLinks(probe.ORG).training(run_id),
                          "budget": budget,
                          "idempotent_receipt": str(STATE)},
                         indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
