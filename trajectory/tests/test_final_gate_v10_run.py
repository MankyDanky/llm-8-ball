"""Offline launcher guards; these tests never instantiate a cloud client."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import final_gate_v10_run as launch


class FinalLauncherTests(unittest.TestCase):
    def test_runtime_digest_is_stable_and_manifest_is_final_only(self) -> None:
        self.assertEqual(launch.current_digest(), launch.current_digest())
        self.assertEqual(launch.TEST_GAMES, 200)
        self.assertEqual({task.split for task in launch.build_spec().tasks}, {"test"})
        self.assertEqual(launch.INFERENCE["temperature"], 0.0)

    def test_source_checkpoint_guard(self) -> None:
        source = Obj(agent_id="agt_ok", base_model_slug=launch.MODEL, status="succeeded")
        checkpoint = Obj(checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                         training_run_id=launch.STEP49_SOURCE_TRAINING_ID,
                         base_model_slug=launch.MODEL, is_deployable=True)
        client = Obj(rl=Obj(runs=Obj(retrieve=lambda _: source),
                            checkpoints=Obj(list=lambda _: [checkpoint])))
        self.assertIs(launch.verified_checkpoint(
            client, project="agt_ok", training_id=launch.STEP49_SOURCE_TRAINING_ID,
            checkpoint_id=launch.BASELINE_CHECKPOINT_ID, baseline=True), checkpoint)
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(client, project="agt_ok", training_id="trn_wrong",
                                       checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                                       baseline=True)
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(client, project="agt_ok",
                                       training_id=launch.STEP49_SOURCE_TRAINING_ID,
                                       checkpoint_id=launch.BASELINE_CHECKPOINT_ID)
        source.base_model_slug = "Qwen/other"
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(client, project="agt_ok",
                                       training_id=launch.STEP49_SOURCE_TRAINING_ID,
                                       checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                                       baseline=True)
        source.base_model_slug = launch.MODEL
        checkpoint.is_deployable = False
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(client, project="agt_ok",
                                       training_id=launch.STEP49_SOURCE_TRAINING_ID,
                                       checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                                       baseline=True)
        checkpoint.is_deployable = True
        checkpoint.checkpoint_id = "cpt_candidate"
        checkpoint.training_run_id = "trn_candidate"
        self.assertIs(launch.verified_checkpoint(
            client, project="agt_ok", training_id="trn_candidate",
            checkpoint_id="cpt_candidate"), checkpoint)

    def test_candidate_selection_is_immutable_and_eval_submission_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            selection = launch.freeze_candidate(
                digest="hash", bench_id="bm_final", training_id="trn_candidate",
                checkpoint_id="cpt_candidate")
            self.assertEqual(selection["checkpoint_id"], "cpt_candidate")
            self.assertEqual(launch.freeze_candidate(
                digest="hash", bench_id="bm_final", training_id="trn_candidate",
                checkpoint_id="cpt_candidate"), selection)
            with self.assertRaises(RuntimeError):
                launch.freeze_candidate(digest="hash", bench_id="bm_final",
                                        training_id="trn_other", checkpoint_id="cpt_other")
            request = launch.evaluation_request(
                role="baseline", bench_id="bm_final", project="agt_ok",
                checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                selected_checkpoint_id="cpt_candidate")
            calls = []

            def create(**kwargs):
                calls.append(kwargs)
                return Obj(eval_run_id="evr_once")

            client = Obj(evals=Obj(create=create))
            links = Obj(evaluation=lambda run_id: f"https://example/{run_id}")
            self.assertEqual(launch.start_eval(client, links, request), "evr_once")
            self.assertEqual(launch.start_eval(client, links, request), "evr_once")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["task_split"], "test")
            self.assertEqual(calls[0]["options"], launch.INFERENCE)
            self.assertEqual(calls[0]["parent_checkpoint_id"],
                             launch.BASELINE_CHECKPOINT_ID)
            self.assertEqual(len(launch.read_state()["operations"]), 1)

    def test_baseline_requires_both_native_seat_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            for seat in (0, 1):
                key, _ = launch.reserve(launch.diagnostic_request("hash", seat))
                launch.update(key, diagnostic_id=f"bmd_{seat}")
            with patch.object(launch, "native_diagnostic", side_effect=[True, True]):
                launch.require_diagnostics(Obj(), "hash")
            with patch.object(launch, "native_diagnostic", side_effect=[True, False]):
                with self.assertRaises(RuntimeError):
                    launch.require_diagnostics(Obj(), "hash")

    def test_native_diagnostic_rejects_nonterminal_or_failed_task(self) -> None:
        task = Obj(status="completed", termination_reason="ENV_DONE", reward=0.5)
        report = Obj(failure=None, tasks=[task])
        client = Obj(diagnostics=Obj(get_status=lambda _: Obj(status="completed"),
                                     get_diagnostics=lambda _: report))
        self.assertTrue(launch.native_diagnostic(client, "bmd_ok"))
        task.termination_reason = "TRUNCATION"
        self.assertFalse(launch.native_diagnostic(client, "bmd_bad"))
        task.termination_reason = "ENV_DONE"
        report.tasks.append(task)
        self.assertFalse(launch.native_diagnostic(client, "bmd_duplicate"))

    def test_uploaded_spec_requires_ready_complete_200_task_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            state = launch.read_state()
            state["specs"]["hash"] = "bm_final"
            launch.write_state(state)
            client = Obj(specs=Obj(retrieve_readiness=lambda _: Obj(ready=True)))
            with patch.object(launch, "task_map", return_value=({str(i): i for i in range(200)},
                                                              "rt_final", "content_hash")):
                self.assertEqual(launch.uploaded_spec(client, digest="hash"),
                                 ("bm_final", "content_hash"))
            with patch.object(launch, "task_map", return_value=({str(i): i for i in range(199)},
                                                              "rt_final", "content_hash")):
                with self.assertRaises(RuntimeError):
                    launch.uploaded_spec(client, digest="hash")


if __name__ == "__main__":
    unittest.main()
