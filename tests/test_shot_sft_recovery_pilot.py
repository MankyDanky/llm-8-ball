from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import shot_sft_recovery_pilot as pilot


class Metric:
    def __init__(self, step=20):
        self.step = step
        self.training_loss = 1.0
        self.learning_rate = 5e-6
        self.training_seconds = 1.0

    def model_dump(self, *, mode):
        return {"step": self.step, "training_loss": self.training_loss}


class RecoveryPilotTests(unittest.TestCase):
    def test_plan_pins_parent_and_respects_allowance(self):
        plan = pilot.request()
        self.assertEqual(plan["parent_checkpoint_id"], pilot.probe.PARENT_CHECKPOINT)
        self.assertEqual(plan["recovery_probe_run_id"], pilot.RECOVERY_RUN)
        self.assertEqual(plan["options"]["batch_size"], 4)
        self.assertEqual(plan["options"]["val_enabled"], False)
        self.assertEqual(pilot.estimate()["allocated_train_tokens"], 20_971_360)
        self.assertLess(pilot.estimate()["estimated_train_usd"], 75)

    def test_budget_refuses_to_spend_reserve(self):
        with patch.object(pilot.probe, "posted_cost_usd", return_value=482.43):
            self.assertGreater(pilot.cost_gate(Mock())["arithmetic_headroom_after_reserves_usd"], 75)
        with patch.object(pilot.probe, "posted_cost_usd", return_value=600.01):
            with self.assertRaisesRegex(RuntimeError, "Pilot budget gate failed"):
                pilot.cost_gate(Mock())

    def test_success_requires_metric_and_deployable_final_checkpoint(self):
        run_id = "trn_pilot_test"
        options = SimpleNamespace(algorithm="sft", dataset_id=pilot.probe.DATASET,
                                  num_steps=20, batch_size=4, max_tokens_per_turn=4096,
                                  val_enabled=False, learning_rate=5e-6,
                                  tokens_per_batch=pilot.probe.CONTEXT_TOKENS_PER_EXAMPLE * 4)
        run = SimpleNamespace(training_run_id=run_id, agent_id=pilot.probe.PROJECT,
                              base_model_slug=pilot.probe.MODEL,
                              parent_checkpoint_id=pilot.probe.PARENT_CHECKPOINT,
                              options=options, status="succeeded", failure=None)
        progress = SimpleNamespace(training_run_id=run_id, status="succeeded",
                                   completed_steps=20)
        checkpoint = SimpleNamespace(training_run_id=run_id, step_index=20,
                                     checkpoint_id="cpt_pilot_test",
                                     base_model_slug=pilot.probe.MODEL, is_deployable=True)
        client = Mock()
        client.rl.runs.retrieve.return_value = run
        client.rl.runs.progress.return_value = progress
        client.sft.runs.list_step_metrics.return_value = [Metric(step) for step in range(1, 21)]
        client.rl.checkpoints.list.return_value = [checkpoint]
        self.assertTrue(pilot.run_status(client, run_id)["pilot_training_verified"])
        client.sft.runs.list_step_metrics.return_value = []
        self.assertFalse(pilot.run_status(client, run_id)["pilot_training_verified"])
        client.sft.runs.list_step_metrics.return_value = [Metric(step) for step in range(1, 21)]
        checkpoint.is_deployable = False
        self.assertFalse(pilot.run_status(client, run_id)["pilot_training_verified"])


if __name__ == "__main__":
    unittest.main()
