"""Offline launcher guards; these tests never instantiate a cloud client."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import replication_gate_v12_run as launch


class ReplicationLauncherTests(unittest.TestCase):
    def test_detached_baseline_requires_exact_live_run_and_options(self) -> None:
        run = Obj(status="running", agent_id="agt_ok", bench_id="bm_replication",
                  base_model_slug=launch.MODEL,
                  parent_checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                  task_selection=Obj(split="test", selected_task_count=800,
                                     available_task_count=800),
                  options=Obj(**launch.INFERENCE))
        client = Obj(evals=Obj(runs=Obj(retrieve=lambda _: run)))
        launch.verify_started_baseline(client, "evr_base", project="agt_ok",
                                       bench_id="bm_replication")
        for field, bad in (("status", "failed"), ("bench_id", "bm_other"),
                           ("parent_checkpoint_id", launch.CANDIDATE_CHECKPOINT_ID)):
            original = getattr(run, field)
            setattr(run, field, bad)
            with self.assertRaisesRegex(RuntimeError, "exact live"):
                launch.verify_started_baseline(client, "evr_base", project="agt_ok",
                                               bench_id="bm_replication")
            setattr(run, field, original)
        run.task_selection.selected_task_count = 799
        with self.assertRaisesRegex(RuntimeError, "800 paired"):
            launch.verify_started_baseline(client, "evr_base", project="agt_ok",
                                           bench_id="bm_replication")
        run.task_selection.selected_task_count = 800
        run.options.temperature = 0.5
        with self.assertRaisesRegex(RuntimeError, "inference options"):
            launch.verify_started_baseline(client, "evr_base", project="agt_ok",
                                           bench_id="bm_replication")

    def test_detached_candidate_submits_without_waiting_for_native_baseline_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ), patch.object(launch, "V10_STATE", Path(directory) / "v10.json"):
            launch.V10_STATE.write_text(json.dumps({"selection": {
                "training_id": launch.CANDIDATE_TRAINING_ID,
                "checkpoint_id": launch.CANDIDATE_CHECKPOINT_ID}}))
            launch.freeze_candidate(digest="digest", bench_id="bm_replication")
            baseline_request = launch.evaluation_request(
                role="baseline", bench_id="bm_replication", project="agt_ok",
                checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                selected_checkpoint_id=launch.CANDIDATE_CHECKPOINT_ID)
            key, _ = launch.reserve(baseline_request)
            launch.update(key, run_id="evr_base")
            client, links = Obj(), Obj()
            with patch.object(launch, "project_id", return_value="agt_ok"), \
                    patch.object(launch, "uploaded_spec", return_value=("bm_replication", "hash")), \
                    patch.object(launch, "require_diagnostics") as diagnostics, \
                    patch.object(launch, "verified_checkpoint"), \
                    patch.object(launch, "verify_started_baseline") as started, \
                    patch.object(launch, "read_run") as audited, \
                    patch.object(launch, "start_eval") as submitted:
                launch.do_candidate(client, links, digest="digest", detached=True)
                diagnostics.assert_called_once_with(client, "digest")
                started.assert_called_once_with(
                    client, "evr_base", project="agt_ok", bench_id="bm_replication")
                audited.assert_not_called()
                request = submitted.call_args.args[2]
                self.assertEqual(request["checkpoint_id"], launch.CANDIDATE_CHECKPOINT_ID)
                self.assertEqual(request["bench_id"], "bm_replication")
                submitted.reset_mock()
                diagnostics.side_effect = RuntimeError("diagnostic failed")
                with self.assertRaisesRegex(RuntimeError, "diagnostic failed"):
                    launch.do_candidate(client, links, digest="digest", detached=True)
                submitted.assert_not_called()
                diagnostics.side_effect = None
                diagnostics.reset_mock()
                started.reset_mock()
                audited.return_value = Obj(checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                                            bench_id="bm_replication")
                launch.do_candidate(client, links, digest="digest")
                audited.assert_called_once_with(client, "evr_base")
                started.assert_not_called()
                submitted.assert_called_once()

    def test_runtime_digest_is_stable_and_manifest_is_replication_only(self) -> None:
        self.assertEqual(launch.current_digest(), launch.current_digest())
        self.assertEqual(launch.TEST_GAMES, 800)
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
        checkpoint.checkpoint_id = launch.CANDIDATE_CHECKPOINT_ID
        checkpoint.training_run_id = launch.CANDIDATE_TRAINING_ID
        self.assertIs(launch.verified_checkpoint(
            client, project="agt_ok", training_id=launch.CANDIDATE_TRAINING_ID,
            checkpoint_id=launch.CANDIDATE_CHECKPOINT_ID), checkpoint)
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(client, project="agt_ok", training_id="trn_other",
                                       checkpoint_id="cpt_other")

    def test_candidate_selection_is_immutable_and_eval_submission_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ), patch.object(launch, "V10_STATE", Path(directory) / "v10.json"):
            launch.V10_STATE.write_text(json.dumps({"selection": {
                "training_id": launch.CANDIDATE_TRAINING_ID,
                "checkpoint_id": launch.CANDIDATE_CHECKPOINT_ID}}))
            selection = launch.freeze_candidate(digest="hash", bench_id="bm_final")
            self.assertEqual(selection["checkpoint_id"], launch.CANDIDATE_CHECKPOINT_ID)
            self.assertEqual(launch.freeze_candidate(digest="hash", bench_id="bm_final"),
                             selection)
            with self.assertRaises(RuntimeError):
                launch.freeze_candidate(digest="changed", bench_id="bm_other")
            request = launch.evaluation_request(
                role="baseline", bench_id="bm_final", project="agt_ok",
                checkpoint_id=launch.BASELINE_CHECKPOINT_ID,
                selected_checkpoint_id=launch.CANDIDATE_CHECKPOINT_ID)
            with self.assertRaises(ValueError):
                launch.evaluation_request(
                    role="candidate", bench_id="bm_final", project="agt_ok",
                    checkpoint_id="cpt_other",
                    selected_checkpoint_id=launch.CANDIDATE_CHECKPOINT_ID)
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
            launch.V10_STATE.write_text(json.dumps({"selection": {
                "training_id": "trn_other", "checkpoint_id": "cpt_other"}}))
            with self.assertRaises(RuntimeError):
                launch.require_source_selection()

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

    def test_uploaded_spec_requires_ready_complete_800_task_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            state = launch.read_state()
            state["specs"]["hash"] = "bm_final"
            launch.write_state(state)
            client = Obj(specs=Obj(retrieve_readiness=lambda _: Obj(ready=True)))
            with patch.object(launch, "task_map", return_value=({str(i): i for i in range(800)},
                                                              "rt_final", "content_hash")):
                self.assertEqual(launch.uploaded_spec(client, digest="hash"),
                                 ("bm_final", "content_hash"))
            with patch.object(launch, "task_map", return_value=({str(i): i for i in range(799)},
                                                              "rt_final", "content_hash")):
                with self.assertRaises(RuntimeError):
                    launch.uploaded_spec(client, digest="hash")


if __name__ == "__main__":
    unittest.main()
