"""Guard optimizer continuity when extending the cloud full-game curriculum."""

import argparse
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import league_v4_run as runner


def arguments(*, resume: bool) -> argparse.Namespace:
    return argparse.Namespace(
        model="35b", source_training_id="trn_league", source_checkpoint_id=None,
        resume_training_state=resume, steps=20, batch_size=4, group_size=4,
        val_interval=10, val_tasks=4, algorithm="gspo", max_concurrent=None,
        reasoning_effort=None, temperature=None, max_output_tokens_per_turn=None,
        max_output_tokens_per_trajectory=None, max_turns=200,
        trajectory_timeout=7200, test_games=80, replicate="primary",
    )


class LeagueV4ResumeTests(unittest.TestCase):
    def test_full_resume_preserves_optimizer_only_on_same_succeeded_spec(self):
        args = arguments(resume=True)
        client = MagicMock()
        source = SimpleNamespace(
            status="succeeded", bench_id="bm_league",
            options=SimpleNamespace(algorithm="gspo", batch_size=4, group_size=4),
        )
        client.rl.runs.retrieve.return_value = source
        client.rl.train.return_value.training_run_id = "trn_continued"
        links = SimpleNamespace(training=lambda run_id: run_id)
        checkpoint = SimpleNamespace(checkpoint_id="cpt_pilot", step_index=10)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "STATE", Path(directory) / "state.json"), \
             patch.object(runner, "latest_checkpoint", return_value=checkpoint), \
             patch.object(runner, "require_diagnostics"), \
             patch.object(runner, "require_baseline"):
            source.bench_id = "bm_other"
            with self.assertRaisesRegex(RuntimeError, "exact league spec"):
                runner.do_train(client, links, args, "bm_league")
            source.bench_id = "bm_league"
            source.options.group_size = 8
            with self.assertRaisesRegex(RuntimeError, "group_size"):
                runner.do_train(client, links, args, "bm_league")
            source.options.group_size = 4
            runner.do_train(client, links, args, "bm_league")

        options = client.rl.train.call_args.kwargs["options"]
        self.assertTrue(options["load_weights_only"])
        self.assertTrue(options["load_optimizer"])
        self.assertTrue(options["load_scheduler"])
        self.assertTrue(options["load_dataset"])
        self.assertEqual(client.rl.train.call_args.kwargs["parent_checkpoint_id"],
                         "cpt_pilot")

    def test_new_curriculum_loads_weights_with_fresh_optimizer(self):
        args = arguments(resume=False)
        client = MagicMock()
        client.rl.train.return_value.training_run_id = "trn_fresh"
        links = SimpleNamespace(training=lambda run_id: run_id)
        checkpoint = SimpleNamespace(checkpoint_id="cpt_shots", step_index=49)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runner, "STATE", Path(directory) / "state.json"), \
             patch.object(runner, "latest_checkpoint", return_value=checkpoint), \
             patch.object(runner, "require_diagnostics"), \
             patch.object(runner, "require_baseline"):
            runner.do_train(client, links, args, "bm_league")
        self.assertTrue(client.rl.train.call_args.kwargs["options"]["load_weights_only"])
        client.rl.runs.retrieve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
