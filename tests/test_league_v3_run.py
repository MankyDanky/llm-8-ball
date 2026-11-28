"""Offline checks for the full-game Trajectory launcher and its spend guards."""

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import league_v3_run as runner
from league_v3.packaging import stage_runtime


def arguments(**overrides):
    defaults = dict(
        model="27b", train_games=4, test_games=2, opponent="physics",
        deployment_id=None, search_simulations=6, episode_id=0,
        source_training_id="trn_shot", source_checkpoint_id=None,
        training_id=None, steps=10,
        batch_size=4, group_size=4, max_concurrent=None, val_interval=5,
        val_tasks=2, algorithm="gspo", reasoning_effort=None, temperature=None,
        max_output_tokens_per_turn=None, max_output_tokens_per_trajectory=None,
        max_turns=200, trajectory_timeout=7200, replicate="primary",
        actor_shots=20, input_tokens=2000, output_tokens=150,
        oversampling=1.5,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class LeagueRunnerTests(unittest.TestCase):
    def test_explicit_source_checkpoint_status_and_metadata_are_verified(self):
        client = MagicMock()
        model = runner.model_slug("27b")
        client.rl.runs.retrieve.return_value = SimpleNamespace(
            status="succeeded", base_model_slug=model)
        old = SimpleNamespace(checkpoint_id="ckpt_old", step_index=25,
                              training_run_id="trn_shot", base_model_slug=model,
                              is_deployable=True)
        new = SimpleNamespace(checkpoint_id="ckpt_new", step_index=100,
                              training_run_id="trn_shot", base_model_slug=model,
                              is_deployable=True)
        blocked = SimpleNamespace(checkpoint_id="ckpt_blocked", step_index=101,
                                  training_run_id="trn_shot", base_model_slug=model,
                                  is_deployable=False)
        client.rl.checkpoints.list.return_value = [old, new, blocked]

        self.assertIs(runner.latest_checkpoint(client, "trn_shot", model), new)
        self.assertIs(runner.latest_checkpoint(client, "trn_shot", model,
                                               "ckpt_old"), old)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_other_run")
        with self.assertRaisesRegex(RuntimeError, "not deployable"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_blocked")
        client.rl.runs.retrieve.return_value.status = "running"
        with self.assertRaisesRegex(RuntimeError, "wait for success"):
            runner.latest_checkpoint(client, "trn_shot", model)
        self.assertIs(runner.latest_checkpoint(client, "trn_shot", model,
                                               "ckpt_old"), old)
        client.rl.runs.retrieve.return_value.status = "cancelled"
        self.assertIs(runner.latest_checkpoint(client, "trn_shot", model,
                                               "ckpt_old"), old)
        with self.assertRaisesRegex(RuntimeError, "wait for success"):
            runner.latest_checkpoint(client, "trn_shot", model)
        client.rl.runs.retrieve.return_value.status = "failed"
        with self.assertRaisesRegex(RuntimeError, "only succeeded, running, or cancelled"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_old")
        client.rl.runs.retrieve.return_value.status = "succeeded"
        client.rl.runs.retrieve.return_value.base_model_slug = "another/model"
        with self.assertRaisesRegex(RuntimeError, "not"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_old")
        client.rl.runs.retrieve.return_value.base_model_slug = model
        old.training_run_id = "trn_other"
        with self.assertRaisesRegex(RuntimeError, "belongs to"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_old")
        old.training_run_id = "trn_shot"
        old.base_model_slug = "another/model"
        with self.assertRaisesRegex(RuntimeError, "uses"):
            runner.latest_checkpoint(client, "trn_shot", model, "ckpt_old")

    def test_snapshot_identity_covers_physics_and_manifest_settings(self):
        args = arguments()
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            digest = runner.runtime_digest(root)
            original = runner.request_key(runner.spec_request(args, digest))
            self.assertNotEqual(original, runner.request_key(
                runner.spec_request(arguments(search_simulations=12), digest)))
            self.assertNotEqual(original, runner.request_key(
                runner.spec_request(arguments(test_games=4), digest)))
            harness = Path(root) / "league_v3" / "harness.py"
            harness.write_text(harness.read_text() + "\n# local test change\n")
            self.assertNotEqual(digest, runner.runtime_digest(root))
            self.assertNotEqual(original, runner.request_key(
                runner.spec_request(args, runner.runtime_digest(root))))

    def test_tokens_cover_longest_game_and_plan_exposes_stress(self):
        args = arguments()
        model = runner.model_slug(args.model)
        evaluation = runner.generation_options(args, model)
        training = runner.generation_options(args, model, training=True)
        self.assertEqual(evaluation["temperature"], 0)
        self.assertEqual(training["temperature"], 1)
        self.assertEqual(training["max_output_tokens_per_trajectory"], 80 * 512)
        self.assertEqual(training["max_turns_per_trajectory"], 200)
        with self.assertRaisesRegex(ValueError, "80 possible actor turns"):
            runner.generation_options(arguments(max_output_tokens_per_trajectory=1000), model)
        nominal = runner.estimate_cost(model=model, steps=10, batch_size=4,
                                       group_size=4, val_interval=5, val_tasks=2,
                                       test_games=2, actor_shots=20,
                                       input_tokens=2000, output_tokens=150,
                                       oversampling=1.5)
        stress = runner.estimate_cost(model=model, steps=10, batch_size=4,
                                      group_size=4, val_interval=5, val_tasks=2,
                                      test_games=2, actor_shots=80,
                                      input_tokens=3000, output_tokens=512,
                                      oversampling=2)
        self.assertGreater(stress["estimated_total_usd"], nominal["estimated_total_usd"] * 5)
        self.assertEqual(nominal["estimated_training_games"], 240)

    def test_training_requires_clean_complete_checkpoint_baseline(self):
        args = arguments()
        model = runner.model_slug(args.model)
        options = runner.generation_options(args, model)
        request = {"kind": "eval", "bench_id": "bm_league", "model": model,
                   "options": options, "checkpoint_id": "ckpt_shot",
                   "replicate": "primary"}
        client = MagicMock()
        client.evals.runs.retrieve.return_value.status = "completed"
        progress = client.evals.runs.progress.return_value
        progress.live.scored_rollouts = 2
        progress.live.failed_rollouts = 0
        progress.remaining_rollouts = 0
        with patch.object(runner, "read_state", return_value={
            "operations": {runner.request_key(request): {"run_id": "evr_full"}}}):
            self.assertEqual(runner.require_baseline(
                client, "bm_league", model, "ckpt_shot", options, 2), "evr_full")
            with self.assertRaisesRegex(RuntimeError, "exact league spec"):
                runner.require_baseline(client, "bm_league", model,
                                        "ckpt_other", options, 2)
            progress.live.scored_rollouts = 1
            with self.assertRaisesRegex(RuntimeError, "did not cleanly score"):
                runner.require_baseline(client, "bm_league", model,
                                        "ckpt_shot", options, 2)
            progress.live.scored_rollouts = 2
            progress.live.failed_rollouts = 1
            with self.assertRaisesRegex(RuntimeError, "did not cleanly score"):
                runner.require_baseline(client, "bm_league", model,
                                        "ckpt_shot", options, 2)

    def test_training_uses_fresh_optimizer_and_is_idempotent(self):
        args = arguments(source_checkpoint_id="ckpt_shot")
        client = MagicMock()
        client.rl.train.return_value.training_run_id = "trn_league"
        links = SimpleNamespace(training=lambda run_id: f"link:{run_id}")
        checkpoint = SimpleNamespace(checkpoint_id="ckpt_shot", step_index=100)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "STATE", Path(directory) / "state.json"), \
             patch.object(runner, "latest_checkpoint", return_value=checkpoint) as select, \
             patch.object(runner, "require_diagnostics"), \
             patch.object(runner, "require_baseline") as baseline:
            runner.do_train(client, links, args, "bm_league")
            runner.do_train(client, links, args, "bm_league")
            client.rl.train.assert_called_once()
            select.assert_called_with(client, "trn_shot", runner.model_slug("27b"),
                                      "ckpt_shot")
            baseline.assert_called_with(client, "bm_league", runner.model_slug("27b"),
                                        "ckpt_shot", runner.generation_options(
                                            args, runner.model_slug("27b")), 2)
            request = client.rl.train.call_args.kwargs
            self.assertEqual(request["parent_checkpoint_id"], "ckpt_shot")
            self.assertTrue(request["options"]["load_weights_only"])
            self.assertEqual(request["options"]["val_temperature"], 0)
            self.assertGreater(request["options"]["max_concurrent_trajectories"], 16)

            # The checkpoint is part of the operation key: repeating one
            # selection is safe, while a distinct selection remains trainable.
            args.source_checkpoint_id = "ckpt_new"
            select.return_value = SimpleNamespace(checkpoint_id="ckpt_new", step_index=150)
            runner.do_train(client, links, args, "bm_league")
            self.assertEqual(client.rl.train.call_count, 2)
            self.assertEqual(client.rl.train.call_args.kwargs["parent_checkpoint_id"],
                             "ckpt_new")

    def test_upload_reuses_saved_id_and_restores_spec_mapping(self):
        args = arguments()
        client = MagicMock()
        client.projects.list.return_value.items = [SimpleNamespace(
            name=runner.PROJECT_NAME, agent_id="agt_pool")]
        client.specs.retrieve_readiness.return_value.ready = True
        links = SimpleNamespace(spec=lambda project, spec: f"link:{project}:{spec}")
        operation = MagicMock()
        operation.id = "op_upload"
        operation.result.return_value.status.bench_id = "bm_league"
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "STATE", Path(directory) / "state.json"), \
             patch.object(runner, "start_push", return_value=operation) as push:
            runner.do_upload(client, links, args)
            state = runner.read_state()
            self.assertEqual(list(state["specs"].values()), ["bm_league"])
            state["specs"] = {}
            runner.write_state(state)
            runner.do_upload(client, links, args)
            self.assertEqual(list(runner.read_state()["specs"].values()), ["bm_league"])
            push.assert_called_once()

    def test_diagnostic_receipt_is_reused_without_duplicate_submission(self):
        args = arguments()
        client = MagicMock()
        client.projects.list.return_value.items = [SimpleNamespace(
            name=runner.PROJECT_NAME, agent_id="agt_pool")]
        receipt = SimpleNamespace(benchmark_diagnostic_id="dgn_league")
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "STATE", Path(directory) / "state.json"), \
             patch.object(runner, "start_task_diagnostic", return_value=receipt) as diagnose:
            runner.do_diagnose(client, args)
            runner.do_diagnose(client, args)
            diagnose.assert_called_once()
            task = diagnose.call_args.args[1]
            self.assertEqual(task.split, "test")
            self.assertIsNotNone(task.runtime)

            # The diagnostic SDK helper has no idempotency key. If a receipt
            # is lost, a retry must stop rather than silently create a twin.
            state = runner.read_state()
            only = next(iter(state["operations"].values()))
            del only["diagnostic_id"]
            runner.write_state(state)
            with self.assertRaisesRegex(RuntimeError, "receipt was lost"):
                runner.do_diagnose(client, args)
            diagnose.assert_called_once()


if __name__ == "__main__":
    unittest.main()
