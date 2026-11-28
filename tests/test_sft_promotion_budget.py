"""The SFT evaluation path must fail before spend when provenance or bills drift."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import sft_promotion_budget as gate


class StepMetric:
    def __init__(self, step):
        self.step = step
        self.training_loss = 1.0
        self.learning_rate = 5e-6
        self.training_seconds = 1.0

    def model_dump(self, *, mode):
        return {"step": self.step, "training_loss": self.training_loss}


class SftPromotionBudgetTests(unittest.TestCase):
    def test_failed_step11_is_exploratory_shot_only(self):
        training_id = gate.EXPLORATORY_TRAINING_ID
        checkpoint_id = gate.EXPLORATORY_CHECKPOINT_ID
        plan = gate.pilot.request()
        run = Obj(
            training_run_id=training_id, status="failed",
            failure=Obj(code="run_failed", context={"stage": "training"},
                        message="The run failed because of an internal error.",
                        model_dump=lambda **_: {"code": "run_failed"}),
            agent_id=gate.AGENT_ID, base_model_slug=gate.MODEL,
            parent_checkpoint_id=gate.PARENT_CHECKPOINT,
            options=Obj(algorithm="sft", dataset_id=gate.pilot.probe.DATASET,
                        num_steps=gate.STEPS, batch_size=gate.pilot.BATCH,
                        max_tokens_per_turn=4096, val_enabled=False,
                        tokens_per_batch=gate.pilot.probe.CONTEXT_TOKENS_PER_EXAMPLE,
                        learning_rate=5e-6),
        )
        progress = Obj(training_run_id=training_id, status="failed",
                       completed_steps=gate.EXPLORATORY_STEP)
        checkpoint = Obj(checkpoint_id=checkpoint_id,
                         training_run_id=training_id, base_model_slug=gate.MODEL,
                         step_index=gate.EXPLORATORY_STEP, is_deployable=True)
        metrics = [StepMetric(step) for step in range(1, gate.EXPLORATORY_STEP + 1)]
        client = Obj(
            organizations=Obj(retrieve_current=lambda: {"organization_key": gate.ORG}),
            rl=Obj(runs=Obj(retrieve=lambda _: run, progress=lambda _: progress),
                   checkpoints=Obj(list=lambda _: [checkpoint])),
            sft=Obj(runs=Obj(list_step_metrics=lambda _: metrics)),
        )
        bills = (483.0069, {training_id: 5.9072,
                            gate.BASELINE_EVALS["shot"]: 0.6442})
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gate, "PILOT_STATE", Path(directory) / "state.json"
        ), patch.object(gate.pilot, "verify_batch4_terminal",
                        return_value={"status": "cancelled"}), patch.object(
            gate, "posted_costs", return_value=bills
        ), patch.object(gate, "in_flight_runs", return_value=[]):
            gate.PILOT_STATE.write_text(json.dumps({
                "run_id": training_id, "request": plan,
                "request_hash": gate.pilot.probe.fingerprint(plan),
                "idempotency_key": gate.pilot.probe.idempotency_key({"batch1_fallback": plan})}))
            result = gate.check_budget(client, "shot", training_id, checkpoint_id)
            self.assertEqual(result["candidate_scope"],
                             "failed_step11_exploratory_shot_only")
            self.assertEqual(result["pilot_posted_usd"], 5.9072)
            for stage in ("league", "break_pair"):
                with self.assertRaisesRegex(RuntimeError, "20 committed optimizer"):
                    gate.check_budget(client, stage, training_id, checkpoint_id)
            with self.assertRaisesRegex(RuntimeError, "20 committed optimizer"):
                gate.check_budget(client, "shot", training_id, "cpt_wrong")
            progress.completed_steps = 10
            with self.assertRaisesRegex(RuntimeError, "terminal internal failure"):
                gate.check_budget(client, "shot", training_id, checkpoint_id)
            progress.completed_steps = gate.EXPLORATORY_STEP
            metrics.pop()
            with self.assertRaisesRegex(RuntimeError, "11 valid committed"):
                gate.check_budget(client, "shot", training_id, checkpoint_id)
            metrics.append(StepMetric(gate.EXPLORATORY_STEP))
            checkpoint.is_deployable = False
            with self.assertRaisesRegex(RuntimeError, "last committed deployable"):
                gate.check_budget(client, "shot", training_id, checkpoint_id)

    def test_pilot_provenance_and_posted_budget(self):
        plan = gate.pilot.request()
        candidate = Obj(
            checkpoint_id="cpt_sft", training_run_id="trn_sft",
            base_model_slug=gate.MODEL, step_index=gate.STEPS,
            is_deployable=True,
        )
        run = Obj(
            training_run_id="trn_sft", status="succeeded", failure=None,
            agent_id=gate.AGENT_ID,
            base_model_slug=gate.MODEL,
            parent_checkpoint_id=gate.PARENT_CHECKPOINT,
            options=Obj(algorithm="sft", num_steps=gate.STEPS,
                        batch_size=gate.pilot.BATCH,
                        max_tokens_per_turn=4096, val_enabled=False,
                        learning_rate=5e-6,
                        tokens_per_batch=gate.pilot.probe.CONTEXT_TOKENS_PER_EXAMPLE * gate.pilot.BATCH,
                        dataset_id=gate.pilot.probe.DATASET),
        )
        batch4 = Obj(
            training_run_id=gate.pilot.BATCH4_RUN, status="cancelled", failure=None,
            agent_id=gate.AGENT_ID, base_model_slug=gate.MODEL,
            parent_checkpoint_id=gate.PARENT_CHECKPOINT,
            options=Obj(algorithm="sft", num_steps=gate.pilot.batch4.STEPS,
                        batch_size=gate.pilot.batch4.BATCH,
                        max_tokens_per_turn=4096, val_enabled=False,
                        learning_rate=5e-6,
                        tokens_per_batch=(gate.pilot.probe.CONTEXT_TOKENS_PER_EXAMPLE *
                                          gate.pilot.batch4.BATCH),
                        dataset_id=gate.pilot.probe.DATASET),
        )
        progress = Obj(training_run_id="trn_sft", status="succeeded",
                       completed_steps=gate.STEPS)
        batch4_progress = Obj(training_run_id=gate.pilot.BATCH4_RUN,
                              status="cancelled", completed_steps=0)
        metrics = [StepMetric(step) for step in range(1, gate.STEPS + 1)]
        costs = [Obj(run_id="trn_sft", cents=1000),
                 Obj(run_id=gate.BASELINE_EVALS["shot"], cents=200),
                 Obj(run_id=gate.BASELINE_EVALS["league"], cents=300)]
        page = Obj(total=len(costs), snapshot_id="snapshot", items=costs)
        client = Obj(
            organizations=Obj(retrieve_current=lambda: {"organization_key": gate.ORG}),
            rl=Obj(runs=Obj(
                retrieve=lambda run_id: batch4 if run_id == gate.pilot.BATCH4_RUN else run,
                progress=lambda run_id: (batch4_progress if run_id == gate.pilot.BATCH4_RUN
                                         else progress)),
                   checkpoints=Obj(list=lambda _: [candidate])),
            sft=Obj(runs=Obj(list_step_metrics=lambda _: metrics)),
            billing=Obj(list_run_costs=lambda **_: page),
        )
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gate, "PILOT_STATE", Path(directory) / "state.json"
        ), patch.object(gate, "in_flight_runs", return_value=[]):
            gate.PILOT_STATE.write_text(json.dumps({
                "run_id": "trn_sft", "request": plan,
                "request_hash": gate.pilot.probe.fingerprint(plan),
                "idempotency_key": gate.pilot.probe.idempotency_key({"batch1_fallback": plan})}))
            result = gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            self.assertEqual(result["next_stage_allowance_usd"], 25.0)
            self.assertEqual(result["prior_batch4_status"], "cancelled")
            self.assertEqual(result["protected_evaluation_allowance_usd"], 100.0)
            self.assertEqual(result["reserves_usd"], 400.0)
            self.assertEqual(result["arithmetic_headroom_usd"], 585.0)
            break_result = gate.check_budget(client, "break_pair", "trn_sft", "cpt_sft")
            self.assertEqual(break_result["next_stage_allowance_usd"], 104.27)
            self.assertEqual(break_result["protected_evaluation_allowance_usd"], 104.27)
            self.assertAlmostEqual(break_result["reserves_usd"], 404.27445168)
            self.assertEqual(break_result["arithmetic_headroom_usd"], 580.73)
            costs.append(Obj(run_id="trn_boundary", cents=58500))
            page.total = len(costs)
            self.assertEqual(gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
                             ["arithmetic_headroom_usd"], 0.0)
            costs[-1].cents += 1
            with self.assertRaisesRegex(RuntimeError, "budget failed"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            costs.pop()
            page.total = len(costs)
            batch4.status = batch4_progress.status = "running"
            with self.assertRaisesRegex(RuntimeError, "still active"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            batch4.status = batch4_progress.status = "cancelled"
            run.status = progress.status = "running"
            with self.assertRaisesRegex(RuntimeError, "20 committed optimizer"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            run.status = progress.status = "succeeded"
            candidate.step_index = gate.STEPS - 1
            with self.assertRaisesRegex(RuntimeError, "20 committed optimizer"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            candidate.step_index = gate.STEPS
            metrics.pop()
            with self.assertRaisesRegex(RuntimeError, "20 committed optimizer"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            metrics.append(StepMetric(gate.STEPS))
            with patch.object(gate, "in_flight_runs", return_value=[{"id": "evr_active"}]):
                with self.assertRaisesRegex(RuntimeError, "active_organization_runs"):
                    gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            costs.append(Obj(run_id="trn_other", cents=70000))
            page.total = len(costs)
            with self.assertRaisesRegex(RuntimeError, "budget failed"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")
            costs.pop()
            costs.pop(0)
            page.total = len(costs)
            with self.assertRaisesRegex(RuntimeError, "pilot bill"):
                gate.check_budget(client, "shot", "trn_sft", "cpt_sft")


if __name__ == "__main__":
    unittest.main()
