"""Local idempotency and fixed-checkpoint checks for the v7 gate runner."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import league_v7_run as runner


class LeagueV7RunnerTest(unittest.TestCase):
    def test_frozen_runtime_and_exact_v4_evaluation_options(self):
        self.assertEqual(runner.checked_digest(), runner.FROZEN_SHA256)
        self.assertEqual(runner.STEP49_CHECKPOINT_ID,
                         "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0")
        self.assertEqual(runner.OPPONENT_DEPLOYMENT_ID,
                         "dpy_03a842c9aa154fc48ab6e6334adb1896")
        self.assertEqual(runner.OPTIONS, {
            "reasoning_effort": "off", "temperature": 0.0,
            "max_output_tokens_per_turn": 1024,
            "max_output_tokens_per_trajectory": 81920,
            "max_turns_per_trajectory": 200,
            "trajectory_timeout_seconds": 7200,
        })

    def test_upload_and_eval_repeat_without_duplicate_cloud_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "state.json"
            links = SimpleNamespace(spec=lambda project, bench: "spec-link",
                                    evaluation=lambda run: "eval-link")
            client = SimpleNamespace(
                specs=SimpleNamespace(retrieve_readiness=lambda bench:
                                      SimpleNamespace(ready=True)),
                evals=SimpleNamespace(create=Mock(return_value=
                                           SimpleNamespace(eval_run_id="evr_one"))),
            )
            operation = SimpleNamespace(
                id="op_one", result=lambda timeout:
                SimpleNamespace(status=SimpleNamespace(bench_id="bm_one")))
            with (patch.object(runner, "STATE", state_path),
                  patch.object(runner, "start_push", return_value=operation) as push,
                  patch.object(runner, "verify_checkpoint"),
                  patch.object(runner, "task_map", return_value=(
                      {}, runner.OPPONENT_DEPLOYMENT_ID, "runtime_one"))):
                with redirect_stdout(StringIO()):
                    for _ in range(2):
                        runner.upload_one(client, "agt_one", links, "v4",
                                          Path(folder), runner.FROZEN_SHA256, 1)
                    self.assertEqual(push.call_count, 1)
                    data = runner.read_state()
                    data["specs"]["v7"] = {"bench_id": "bm_two"}
                    runner.write_state(data)
                    for _ in range(2):
                        runner.evaluate(client, "agt_one", links, "v4",
                                        runner.FROZEN_SHA256)
                self.assertEqual(client.evals.create.call_count, 1)
                self.assertEqual(client.evals.create.call_args.kwargs[
                    "parent_checkpoint_id"], runner.STEP49_CHECKPOINT_ID)
                self.assertEqual(client.evals.create.call_args.kwargs["options"],
                                 runner.OPTIONS)


if __name__ == "__main__":
    unittest.main()
