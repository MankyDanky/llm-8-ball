import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import league_v5_run as runner


DEPLOYMENT = "dpy_03a842c9aa154fc48ab6e6334adb1896"


def arguments(**overrides):
    values = dict(
        model="35b", opponent="frozen", deployment_id=DEPLOYMENT,
        search_simulations=24, episode_id=0, source_training_id="trn_source",
        checkpoint_id="cpt_source", steps=5, batch_size=4, group_size=4,
        max_concurrent=20, val_interval=10, val_tasks=4, replicate="primary",
        wait_seconds=45,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class LeagueV5LauncherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        state_patch = patch.object(runner, "STATE", Path(temporary.name) / "state.json")
        state_patch.start()
        self.addCleanup(state_patch.stop)

    def test_immutable_spec_identity_includes_server_digest_and_opponent(self):
        args = arguments()
        digest = runner.current_digest()
        configuration = runner.spec_request(args, digest)
        self.assertEqual(configuration["runtime_digest"], digest)
        self.assertEqual(configuration["test_games"], 80)
        self.assertEqual(configuration["train_games"], 1000)
        self.assertEqual(configuration["deployment_id"], DEPLOYMENT)
        self.assertNotEqual(runner.current_spec_key(args, digest),
                            runner.current_spec_key(arguments(deployment_id="dpy_other"), digest))
        self.assertNotEqual(runner.current_spec_key(args, digest),
                            runner.current_spec_key(args, "different-digest"))

    def test_reservation_and_baseline_are_idempotent_and_full_length(self):
        client = MagicMock()
        client.evals.create.return_value = SimpleNamespace(eval_run_id="evr_baseline")
        links = SimpleNamespace(evaluation=lambda run_id: f"link:{run_id}")
        args = arguments()
        with patch.object(runner, "verify_checkpoint") as verified:
            self.assertEqual(runner.baseline(client, links, args, "bm_v5"), "evr_baseline")
            self.assertEqual(runner.baseline(client, links, args, "bm_v5"), "evr_baseline")
        verified.assert_called()
        client.evals.create.assert_called_once()
        kwargs = client.evals.create.call_args.kwargs
        self.assertEqual(kwargs["task_split"], "test")
        self.assertEqual(kwargs["parent_checkpoint_id"], "cpt_source")
        self.assertEqual(kwargs["options"]["temperature"], 0.0)
        self.assertEqual(kwargs["options"]["max_output_tokens_per_trajectory"], 81920)
        record = next(iter(runner.read_state()["operations"].values()))
        self.assertEqual(record["request"]["task_count"], 80)

    def test_pilot_reuses_request_and_loads_only_weights_after_gates(self):
        client = MagicMock()
        client.rl.train.return_value = SimpleNamespace(training_run_id="trn_pilot")
        links = SimpleNamespace(training=lambda run_id: f"link:{run_id}")
        args = arguments()
        checkpoint = SimpleNamespace(checkpoint_id="cpt_source")
        with (patch.object(runner, "verify_checkpoint", return_value=checkpoint),
              patch.object(runner, "require_diagnostics") as diagnostics,
              patch.object(runner, "require_baseline") as baseline):
            self.assertEqual(runner.train(client, links, args, "bm_v5", "digest"),
                             "trn_pilot")
            self.assertEqual(runner.train(client, links, args, "bm_v5", "digest"),
                             "trn_pilot")
        diagnostics.assert_called_with(client, args, "digest", runner.model_slug("35b"))
        baseline.assert_called_with(client, "bm_v5", runner.model_slug("35b"),
                                    "cpt_source", "primary")
        client.rl.train.assert_called_once()
        options = client.rl.train.call_args.kwargs["options"]
        self.assertEqual(options["algorithm"], "gspo")
        self.assertTrue(options["load_weights_only"])
        self.assertEqual(options["temperature"], 1.0)
        self.assertEqual(options["val_temperature"], 0.0)
        self.assertEqual(options["num_steps"], 5)

    def test_baseline_and_diagnostic_gates_reject_incomplete_results(self):
        client = MagicMock()
        model = runner.model_slug("35b")
        args = arguments()
        digest = "digest"
        for episode_id in (0, 1):
            request = {"kind": "diagnose", "spec": runner.spec_request(args, digest),
                       "model": model, "episode_id": episode_id,
                       "options": runner.generation_options()}
            key, _ = runner.reserve(request)
            runner.update(key, diagnostic_id=f"bmd_{episode_id}")
        client.diagnostics.get_status.return_value = SimpleNamespace(status="completed")
        client.diagnostics.get_diagnostics.return_value = SimpleNamespace(
            failure=None, tasks=[SimpleNamespace(status="completed",
                                                 termination_reason="ENV_DONE",
                                                 reward=0.0)])
        runner.require_diagnostics(client, args, digest, model)
        self.assertEqual(client.diagnostics.get_status.call_count, 2)
        client.diagnostics.get_diagnostics.return_value.tasks[0].termination_reason = "ERROR"
        with self.assertRaisesRegex(RuntimeError, "no clean native grade"):
            runner.require_diagnostics(client, args, digest, model)

        request = {"kind": "baseline", "bench_id": "bm_v5", "model": model,
                   "checkpoint_id": "cpt_source", "task_split": "test",
                   "task_count": 80, "options": runner.generation_options(),
                   "replicate": "primary"}
        key, _ = runner.reserve(request)
        runner.update(key, run_id="evr_baseline")
        client.evals.runs.retrieve.return_value = SimpleNamespace(status="completed")
        client.evals.runs.progress.return_value = SimpleNamespace(
            live=SimpleNamespace(scored_rollouts=79, failed_rollouts=0),
            remaining_rollouts=1)
        with self.assertRaisesRegex(RuntimeError, "did not cleanly score all 80"):
            runner.require_baseline(client, "bm_v5", model, "cpt_source", "primary")
        client.evals.runs.progress.return_value.live.scored_rollouts = 80
        client.evals.runs.progress.return_value.remaining_rollouts = 0
        self.assertEqual(runner.require_baseline(client, "bm_v5", model,
                                                 "cpt_source", "primary"),
                         "evr_baseline")

    def test_upload_reuses_exact_spec_and_recovers_saved_operation(self):
        client = MagicMock()
        client.projects.list.return_value.items = [SimpleNamespace(
            name=runner.PROJECT_NAME, agent_id="agt_pool")]
        client.specs.retrieve_readiness.return_value = SimpleNamespace(ready=True)
        links = SimpleNamespace(spec=lambda project, bench_id: f"link:{bench_id}")
        operation = SimpleNamespace(id="op_upload", result=lambda timeout:
                                    SimpleNamespace(status=SimpleNamespace(bench_id="bm_v5")))
        with patch.object(runner, "start_push", return_value=operation) as started:
            runner.upload(client, links, arguments())
            runner.upload(client, links, arguments())
        started.assert_called_once()
        self.assertEqual(len(runner.read_state()["specs"]), 1)

    def test_pilot_step_limit_and_source_checkpoint_validation(self):
        client = MagicMock()
        links = SimpleNamespace(training=lambda run_id: f"link:{run_id}")
        with self.assertRaisesRegex(ValueError, "Pilot --steps"):
            runner.train(client, links, arguments(steps=26), "bm_v5", "digest")
        model = runner.model_slug("35b")
        client.projects.list.return_value.items = [SimpleNamespace(
            name=runner.PROJECT_NAME, agent_id="agt_pool")]
        client.rl.runs.retrieve.return_value = SimpleNamespace(
            base_model_slug=model, agent_id="agt_pool", status="succeeded")
        checkpoint = SimpleNamespace(checkpoint_id="cpt_source",
                                     training_run_id="trn_source",
                                     base_model_slug=model, is_deployable=True)
        client.rl.checkpoints.list.return_value = [checkpoint]
        self.assertIs(runner.verify_checkpoint(client, "trn_source", "cpt_source", model),
                      checkpoint)
        checkpoint.is_deployable = False
        with self.assertRaisesRegex(ValueError, "not deployable"):
            runner.verify_checkpoint(client, "trn_source", "cpt_source", model)


if __name__ == "__main__":
    unittest.main()
