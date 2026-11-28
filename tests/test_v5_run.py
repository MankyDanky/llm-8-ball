import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import physics_v5_run as runner


class V5LauncherTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        state_patch = patch.object(runner, "STATE", Path(self.temporary.name) / "state.json")
        state_patch.start()
        self.addCleanup(state_patch.stop)

    def test_reservations_are_deterministic_and_persistent(self):
        request = {"kind": "eval", "checkpoint_id": "cpt_abc", "options": {"temperature": 0}}
        first_key, first = runner.reserve(request)
        runner.update(first_key, run_id="evr_abc")
        second_key, second = runner.reserve(request)
        self.assertEqual(first_key, second_key)
        self.assertEqual(first["idempotency_key"], second["idempotency_key"])
        self.assertEqual(second["run_id"], "evr_abc")
        self.assertEqual(len(runner.read_state()["operations"]), 1)

    def test_eval_is_fixed_zero_temperature_300_test_states_and_idempotent(self):
        client = MagicMock()
        client.evals.create.return_value = SimpleNamespace(eval_run_id="evr_abc")
        links = SimpleNamespace(evaluation=lambda run_id: f"link:{run_id}")
        args = SimpleNamespace(model="35b", source_training_id="trn_abc",
                               checkpoint_id="cpt_abc", replicate="primary")
        with patch.object(runner, "verify_checkpoint") as verified:
            self.assertEqual(runner.evaluate(client, links, args, "bm_v5"), "evr_abc")
            self.assertEqual(runner.evaluate(client, links, args, "bm_v5"), "evr_abc")
        verified.assert_called()
        client.evals.create.assert_called_once()
        kwargs = client.evals.create.call_args.kwargs
        self.assertEqual(kwargs["task_split"], "test")
        self.assertEqual(kwargs["options"]["temperature"], 0.0)
        self.assertEqual(kwargs["options"]["reasoning_effort"], "off")
        request = next(iter(runner.read_state()["operations"].values()))["request"]
        self.assertEqual(request["task_count"], 300)

    def test_training_only_loads_weights_after_matching_gates(self):
        client = MagicMock()
        client.rl.train.return_value = SimpleNamespace(training_run_id="trn_v5")
        links = SimpleNamespace(training=lambda run_id: f"link:{run_id}")
        args = SimpleNamespace(model="35b", source_training_id="trn_abc",
                               checkpoint_id="cpt_abc", steps=25, batch_size=4,
                               group_size=4, max_concurrent=20, val_interval=5,
                               val_tasks=32, replicate="primary")
        checkpoint = SimpleNamespace(checkpoint_id="cpt_abc")
        with (patch.object(runner, "verify_checkpoint", return_value=checkpoint),
              patch.object(runner, "require_diagnostics") as diagnostics,
              patch.object(runner, "require_complete_evaluation") as evaluation):
            self.assertEqual(runner.train(client, links, args, "bm_v5", "digest"), "trn_v5")
            self.assertEqual(runner.train(client, links, args, "bm_v5", "digest"), "trn_v5")
        diagnostics.assert_called()
        evaluation.assert_called()
        client.rl.train.assert_called_once()
        options = client.rl.train.call_args.kwargs["options"]
        self.assertTrue(options["load_weights_only"])
        self.assertEqual(options["num_steps"], 25)
        self.assertEqual(options["temperature"], 1.0)
        self.assertEqual(options["val_temperature"], 0.0)

    def test_checkpoint_must_match_model_project_and_deployability(self):
        client = MagicMock()
        model = runner.model_slug("35b")
        client.projects.list.return_value.items = [SimpleNamespace(
            name=runner.PROJECT_NAME, agent_id="agt_pool")]
        client.rl.runs.retrieve.return_value = SimpleNamespace(
            base_model_slug=model, agent_id="agt_pool")
        checkpoint = SimpleNamespace(checkpoint_id="cpt_abc",
                                     base_model_slug=model, is_deployable=True)
        client.rl.checkpoints.list.return_value = [checkpoint]
        self.assertIs(runner.verify_checkpoint(client, "trn_abc", "cpt_abc", model),
                      checkpoint)
        checkpoint.is_deployable = False
        with self.assertRaisesRegex(ValueError, "not deployable"):
            runner.verify_checkpoint(client, "trn_abc", "cpt_abc", model)

    def test_plan_digest_and_generation_settings_are_stable(self):
        self.assertEqual(runner.current_digest(), runner.current_digest())
        self.assertEqual(runner.generation_options()["temperature"], 0.0)
        self.assertEqual(runner.generation_options(training=True)["temperature"], 1.0)
        with self.assertRaises(ValueError):
            runner.generation_options(temperature=-0.1)


if __name__ == "__main__":
    unittest.main()
