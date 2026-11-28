"""Read-only pre-spend gate for the v4-shot SFT pilot's independent evaluations.

Run before each candidate evaluation. This module makes no cloud resources:

    uv run python sft_promotion_budget.py shot --training-id trn_... --checkpoint-id cpt_...
    uv run python sft_promotion_budget.py league --training-id trn_... --checkpoint-id cpt_...

The matching v9 launchers also call ``check_budget`` automatically when using
their explicit frozen-benchmark override. The dollar check is a conservative
arithmetic gate against user-reported starting credits, not a wallet balance
or provider-side dollar cap.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from trajectory import Client

from search_guided_v1_pilot import in_flight_runs
import shot_sft_batch1_fallback as pilot


AGENT_ID = pilot.probe.PROJECT
MODEL = pilot.probe.MODEL
PARENT_CHECKPOINT = pilot.probe.PARENT_CHECKPOINT
PILOT_STATE = pilot.STATE
STEPS = pilot.STEPS
EXPLORATORY_TRAINING_ID = "trn_12007545981f4e06986ac2aa41e1772f"
EXPLORATORY_STEP = 11
EXPLORATORY_CHECKPOINT_ID = "cpt_c47b96a2-7dfb-4235-b6a6-e3814b05b99d"


ORG = "sf-hackathon"
CEILING_USD = 1000.0
UNSETTLED_RESERVE_USD = 75.0
FUTURE_EVAL_RESERVE_USD = 100.0
RETAINED_MARGIN_USD = 150.0
BASELINE_EVALS = {
    "shot": "evr_510b48b98d3b45b98d959d870c7dd51a",
    "league": "evr_b3632613e70c44a1ba16a2f255f2c844",
}
# A previously billed 200-game medium-reasoning comparison cost $17.37907528.
# Its per-game price is a conservative floor for the 400-game break pair.
HISTORICAL_200_GAME_USD = 17.37907528
ALLOWANCE_FLOORS_USD = {"shot": 25.0, "league": 25.0,
                        "break_pair": 3 * HISTORICAL_200_GAME_USD * 2}


def _valid_cents(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value) or value < 0:
        raise RuntimeError(f"Billing returned invalid cents: {value!r}")
    return float(value)


def posted_costs(client: Client) -> tuple[float, dict[str, float]]:
    """Read one stable, complete organization billing snapshot."""
    first = client.billing.list_run_costs(limit=50, offset=0)
    if type(first.total) is not int or first.total <= 0 or \
            first.total < len(first.items):
        raise RuntimeError("Billing returned no complete cost snapshot")
    by_run: dict[str, float] = {}
    for offset in range(0, first.total, 50):
        page = first if offset == 0 else client.billing.list_run_costs(limit=50,
                                                                        offset=offset)
        if page.total != first.total or page.snapshot_id != first.snapshot_id:
            raise RuntimeError("Billing snapshot changed during pagination")
        for item in page.items:
            if not isinstance(item.run_id, str) or not item.run_id or \
                    item.run_id in by_run:
                raise RuntimeError("Billing has duplicate or missing run IDs")
            by_run[item.run_id] = _valid_cents(item.cents) / 100
    if len(by_run) != first.total:
        raise RuntimeError("Billing pagination omitted run costs")
    return sum(by_run.values()), by_run


def verified_sft_candidate(client: Client, training_id: str,
                           checkpoint_id: str, stage: str) -> str:
    """Bind full promotion to step 20; permit one failed-run exploratory shot."""
    if not Path(PILOT_STATE).is_file():
        raise RuntimeError("Saved SFT batch-one fallback state is missing")
    saved = json.loads(Path(PILOT_STATE).read_text())
    plan = pilot.request()
    if (saved.get("run_id") != training_id or
            saved.get("request") != plan or
            saved.get("request_hash") != pilot.probe.fingerprint(plan) or
            saved.get("idempotency_key") !=
            pilot.probe.idempotency_key({"batch1_fallback": plan})):
        raise RuntimeError("Candidate is not the saved SFT batch-one fallback")
    if (stage == "shot" and training_id == EXPLORATORY_TRAINING_ID and
            checkpoint_id == EXPLORATORY_CHECKPOINT_ID):
        run = pilot.verify_run(client, training_id)
        progress = client.rl.runs.progress(training_id)
        failure = run.failure
        if (run.status != "failed" or progress.training_run_id != training_id or
                progress.status != "failed" or
                progress.completed_steps != EXPLORATORY_STEP or
                failure is None or failure.code != "run_failed" or
                failure.context.get("stage") != "training" or
                "internal error" not in failure.message.lower()):
            raise RuntimeError("Exploratory SFT run is not the pinned terminal internal failure at step 11")
        metrics = list(client.sft.runs.list_step_metrics(training_id))
        if (len(metrics) != EXPLORATORY_STEP or
                {metric.step for metric in metrics} !=
                set(range(1, EXPLORATORY_STEP + 1)) or
                not all(metric.training_seconds > 0 and
                        math.isfinite(metric.training_seconds) and
                        metric.training_loss is not None and
                        math.isfinite(metric.training_loss) and
                        metric.learning_rate is not None and
                        math.isfinite(metric.learning_rate) and
                        metric.learning_rate > 0 for metric in metrics)):
            raise RuntimeError("Exploratory SFT run lacks exactly 11 valid committed optimizer metrics")
        checkpoints = list(client.rl.checkpoints.list(training_id))
        selected = [cp for cp in checkpoints if cp.step_index == EXPLORATORY_STEP]
        if (len(selected) != 1 or
                any(cp.step_index > EXPLORATORY_STEP for cp in checkpoints) or
                selected[0].checkpoint_id != checkpoint_id or
                selected[0].training_run_id != training_id or
                selected[0].base_model_slug != MODEL or
                not selected[0].is_deployable or
                checkpoint_id == PARENT_CHECKPOINT):
            raise RuntimeError("Exploratory checkpoint is not the last committed deployable step-11 weight set")
        return "failed_step11_exploratory_shot_only"
    status = pilot.run_status(client, training_id)
    if not status["fallback_training_verified"]:
        raise RuntimeError("SFT pilot lacks all 20 committed optimizer metrics")
    if status["step_20_checkpoint_id"] != checkpoint_id:
        raise RuntimeError("Candidate is not the committed final 20-step checkpoint")
    return "succeeded_step20_promotion_candidate"


def check_budget(client: Client, stage: str, training_id: str,
                 checkpoint_id: str) -> dict:
    if stage not in ALLOWANCE_FLOORS_USD:
        raise ValueError(f"Unknown SFT promotion budget stage: {stage}")
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}")
    candidate_scope = verified_sft_candidate(client, training_id, checkpoint_id,
                                             stage)
    # Dataset-based SFT runs have no benchmark ID, so the spec-run scan below
    # cannot see the prior batch-four pilot. Verify its terminal state directly.
    batch4 = pilot.verify_batch4_terminal(client, allow_after_success=False)
    posted, by_run = posted_costs(client)
    pilot_cost = by_run.get(training_id, 0.0)
    if pilot_cost <= 0:
        raise RuntimeError("Completed SFT pilot bill has not posted")
    baseline_id = BASELINE_EVALS.get(stage)
    baseline_cost = by_run.get(baseline_id, 0.0) if baseline_id else 0.0
    if baseline_id and baseline_cost <= 0:
        raise RuntimeError(f"Frozen {stage} baseline bill has not posted")
    projected = max(ALLOWANCE_FLOORS_USD[stage], 3 * baseline_cost)
    active = in_flight_runs(client, project=AGENT_ID)
    protected_evaluation = max(FUTURE_EVAL_RESERVE_USD, projected)
    reserve = (UNSETTLED_RESERVE_USD + protected_evaluation +
               RETAINED_MARGIN_USD + pilot.UNPOSTED_BATCH4_RESERVE_USD)
    headroom = CEILING_USD - posted - reserve
    result = {
        "stage": stage,
        "candidate_training_id": training_id,
        "candidate_checkpoint_id": checkpoint_id,
        "candidate_scope": candidate_scope,
        "prior_batch4_status": batch4["status"],
        "pilot_posted_usd": round(pilot_cost, 4),
        "baseline_eval_id": baseline_id,
        "baseline_posted_usd": round(baseline_cost, 4) if baseline_id else None,
        "posted_organization_usd": round(posted, 4),
        "next_stage_allowance_usd": round(projected, 2),
        "protected_evaluation_allowance_usd": round(protected_evaluation, 2),
        "reserves_usd": reserve,
        "user_reported_credit_ceiling_usd": CEILING_USD,
        "arithmetic_headroom_usd": round(headroom, 2),
        "wallet_balance_verified": False,
        "unposted_charges_included": False,
        "visible_active_organization_runs": active,
    }
    if headroom < 0 or active:
        raise RuntimeError(f"SFT evaluation budget failed: {json.dumps(result)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(ALLOWANCE_FLOORS_USD))
    parser.add_argument("--training-id", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    args = parser.parse_args()
    print(json.dumps(check_budget(Client(), args.stage, args.training_id,
                                  args.checkpoint_id), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
