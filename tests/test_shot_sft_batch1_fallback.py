from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import shot_sft_batch1_fallback as fallback


class Metric:
    def __init__(self, step: int):
        self.step = step
        self.training_loss = 0.8
        self.learning_rate = 5e-6
        self.training_seconds = 1.0


class Batch1FallbackTests(unittest.TestCase):
    def test_plan_and_cost_are_pinned(self):
        request = fallback.request()
        self.assertEqual(request["batch4_run_id"], fallback.BATCH4_RUN)
        self.assertEqual(request["dataset_id"], fallback.probe.DATASET)
        self.assertEqual(request["parent_checkpoint_id"],
                         fallback.probe.PARENT_CHECKPOINT)
        self.assertEqual(request["options"], {
            "num_steps": 20, "batch_size": 1, "max_tokens_per_turn": 4096,
            "val_enabled": False, "learning_rate": 5e-6,
        })
        self.assertEqual(fallback.estimate()["allocated_train_tokens"], 5_242_840)
        self.assertAlmostEqual(fallback.estimate()["estimated_train_usd"], 10.7709, places=3)

    def test_active_prior_is_blocked_even_with_success_override(self):
        client = Mock()
        for status in ("pending", "running"):
            with self.subTest(status=status):
                client.rl.runs.progress.return_value = SimpleNamespace(
                    training_run_id=fallback.BATCH4_RUN, status=status,
                    completed_steps=0)
                with patch.object(fallback.batch4, "verify_run",
                                  return_value=SimpleNamespace(status=status)):
                    with self.assertRaisesRegex(RuntimeError, "still active"):
                        fallback.verify_batch4_terminal(client,
                                                       allow_after_success=True)

    def test_terminal_failed_or_cancelled_qualifies_and_success_needs_override(self):
        client = Mock()
        for status in ("failed", "cancelled", "succeeded"):
            with self.subTest(status=status):
                client.rl.runs.progress.return_value = SimpleNamespace(
                    training_run_id=fallback.BATCH4_RUN, status=status,
                    completed_steps=0)
                run = SimpleNamespace(status=status, failure=None)
                with patch.object(fallback.batch4, "verify_run", return_value=run):
                    if status == "succeeded":
                        with self.assertRaisesRegex(RuntimeError, "explicit"):
                            fallback.verify_batch4_terminal(client,
                                                           allow_after_success=False)
                    else:
                        self.assertEqual(
                            fallback.verify_batch4_terminal(
                                client, allow_after_success=False)["status"], status)
                    self.assertEqual(
                        fallback.verify_batch4_terminal(
                            client, allow_after_success=True)["status"], status)

    def test_cost_gate_keeps_prior_run_reserve(self):
        with patch.object(fallback.probe, "posted_cost_usd", return_value=482.43):
            result = fallback.cost_gate(Mock())
        self.assertEqual(result["additional_batch4_reserve_usd"], 75.0)
        self.assertGreater(result["arithmetic_headroom_after_reserves_usd"], 20)
        with patch.object(fallback.probe, "posted_cost_usd", return_value=580.01):
            with self.assertRaisesRegex(RuntimeError, "Fallback budget gate failed"):
                fallback.cost_gate(Mock())

    def test_success_requires_all_metrics_and_deployable_final(self):
        run_id = "trn_fallback_test"
        options = SimpleNamespace(algorithm="sft", dataset_id=fallback.probe.DATASET,
                                  num_steps=20, batch_size=1, max_tokens_per_turn=4096,
                                  val_enabled=False, learning_rate=5e-6,
                                  tokens_per_batch=fallback.probe.CONTEXT_TOKENS_PER_EXAMPLE)
        run = SimpleNamespace(training_run_id=run_id, agent_id=fallback.probe.PROJECT,
                              base_model_slug=fallback.probe.MODEL,
                              parent_checkpoint_id=fallback.probe.PARENT_CHECKPOINT,
                              options=options, status="succeeded", failure=None)
        progress = SimpleNamespace(training_run_id=run_id, status="succeeded",
                                   completed_steps=20)
        checkpoint = SimpleNamespace(training_run_id=run_id, step_index=20,
                                     checkpoint_id="cpt_fallback_test",
                                     base_model_slug=fallback.probe.MODEL,
                                     is_deployable=True)
        client = Mock()
        client.rl.runs.retrieve.return_value = run
        client.rl.runs.progress.return_value = progress
        client.sft.runs.list_step_metrics.return_value = [Metric(i) for i in range(1, 21)]
        client.rl.checkpoints.list.return_value = [checkpoint]
        self.assertTrue(fallback.run_status(client, run_id)["fallback_training_verified"])
        client.sft.runs.list_step_metrics.return_value = [Metric(i) for i in range(1, 20)]
        self.assertFalse(fallback.run_status(client, run_id)["fallback_training_verified"])
        client.sft.runs.list_step_metrics.return_value = [Metric(i) for i in range(1, 21)]
        checkpoint.is_deployable = False
        self.assertFalse(fallback.run_status(client, run_id)["fallback_training_verified"])


if __name__ == "__main__":
    unittest.main()
