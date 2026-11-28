from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import shot_sft_recovery_probe as probe


class StepMetric:
    def __init__(self, *, training_loss=1.2):
        self.step = 1
        self.training_seconds = 5.0
        self.training_loss = training_loss
        self.learning_rate = 5e-6

    def model_dump(self, *, mode):
        return {"step": self.step, "training_loss": self.training_loss}


class RecoveryProbeTests(unittest.TestCase):
    def test_plan_is_fixed_and_under_allowance(self):
        plan = probe.request()
        self.assertEqual(plan["options"], {
            "num_steps": 1, "batch_size": 1, "max_tokens_per_turn": 4096,
            "val_enabled": False, "learning_rate": 5e-6,
        })
        self.assertEqual(probe.estimate()["allocated_train_tokens"], 262_142)
        self.assertLess(probe.estimate()["train_estimate_usd"], 5)
        self.assertEqual(probe.idempotency_key(plan), probe.idempotency_key(plan))

    def test_cost_gate_keeps_reserves_and_allowance(self):
        with patch.object(probe, "posted_cost_usd", return_value=482.43):
            result = probe.cost_gate(Mock())
        self.assertGreater(result["arithmetic_headroom_after_reserves_usd"], 5)
        with patch.object(probe, "posted_cost_usd", return_value=670.01):
            with self.assertRaisesRegex(RuntimeError, "headroom below"):
                probe.cost_gate(Mock())

    def test_success_requires_metric_and_deployable_step_one_checkpoint(self):
        run_id = "trn_test_recovery"
        options = SimpleNamespace(algorithm="sft", dataset_id=probe.DATASET,
                                  num_steps=1, batch_size=1, max_tokens_per_turn=4096,
                                  val_enabled=False, learning_rate=5e-6,
                                  tokens_per_batch=262_142)
        run = SimpleNamespace(training_run_id=run_id, agent_id=probe.PROJECT,
                              base_model_slug=probe.MODEL,
                              parent_checkpoint_id=probe.PARENT_CHECKPOINT,
                              options=options, status="succeeded", failure=None)
        progress = SimpleNamespace(training_run_id=run_id, status="succeeded",
                                   completed_steps=1)
        checkpoint = SimpleNamespace(training_run_id=run_id, step_index=1,
                                     checkpoint_id="cpt_test_recovery",
                                     base_model_slug=probe.MODEL, is_deployable=True)
        client = Mock()
        client.rl.runs.retrieve.return_value = run
        client.rl.runs.progress.return_value = progress
        client.sft.runs.list_step_metrics.return_value = [StepMetric()]
        client.rl.checkpoints.list.return_value = [checkpoint]
        self.assertTrue(probe.probe_status(client, run_id)["recovery_probe_passed"])
        client.sft.runs.list_step_metrics.return_value = []
        result = probe.probe_status(client, run_id)
        self.assertFalse(result["recovery_probe_passed"])
        self.assertIn("verification_error", result)
        client.sft.runs.list_step_metrics.return_value = [StepMetric()]
        checkpoint.is_deployable = False
        self.assertFalse(probe.probe_status(client, run_id)["recovery_probe_passed"])


if __name__ == "__main__":
    unittest.main()
