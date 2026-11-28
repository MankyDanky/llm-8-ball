"""Focused local checks for the paired, guarded prompt comparison."""

from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import prompt_gate_v12_run as launcher
from physics_v3.prompt import render_prompt
from prompt_gate_v12.harness import play_game, run
from prompt_gate_v12.openings import (BREAK_BASE, POST_BASE,
                                      audit_prior_openings, game_identities,
                                      verify_openings)
from prompt_gate_v12.packaging import runtime_digest, stage_runtime
from prompt_gate_v12.report import paired_summary
from prompt_gate_v12.spec import GAME_COUNT, build_spec
from prompt_v12.coverage import render_prompt as covered_prompt


def simple_shot(task: dict, _: str) -> str:
    shot = {"intent": "break" if task["phase"] == "break" else "safety",
            "angle_deg": 90.0, "power": 0.7, "side_spin": 0.0,
            "top_spin": 0.0, "elevation_deg": 0.0}
    if task["placement"] != "none":
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        shot.update(cue_x=cue["x"], cue_y=cue["y"])
    return json.dumps(shot)


class PromptGateTests(unittest.TestCase):
    def test_fresh_frozen_racks_and_complete_paired_tasks(self) -> None:
        openings = verify_openings()
        self.assertEqual(len(openings), 50)
        self.assertGreater(audit_prior_openings(), 1000)
        identities = game_identities()
        self.assertEqual(len(identities), GAME_COUNT)
        self.assertEqual(len(set(identities)), 200)
        for kind, seed in openings:
            self.assertEqual(
                {(candidate_kind, candidate_seed, seat, variant)
                 for candidate_kind, candidate_seed, seat, variant in identities
                 if (candidate_kind, candidate_seed) == (kind, seed)},
                {(kind, seed, seat, variant) for seat in (0, 1)
                 for variant in ("v4", "v12")},
            )
        spec = build_spec()
        self.assertEqual(len(spec.tasks), 200)
        self.assertEqual({task.split for task in spec.tasks}, {"test"})

    def test_one_actor_shot_changes_only_open_table_advice(self) -> None:
        prompts = {}
        histories = {}
        for variant in ("v4", "v12"):
            seen = []

            def actor(task: dict, text: str) -> str:
                seen.append((task, text))
                return simple_shot(task, text)

            _result, summary = play_game("post", POST_BASE, 0, variant,
                                         actor, simple_shot, max_shots=1)
            self.assertEqual(len(seen), 1)
            self.assertEqual(summary["actor_prompt_sha256"],
                             [hashlib.sha256(seen[0][1].encode()).hexdigest()])
            prompts[variant] = seen[0][1]
            histories[variant] = summary["history"]
        self.assertNotEqual(prompts["v4"], prompts["v12"])
        self.assertTrue(prompts["v4"].endswith(render_prompt(seen[0][0])))
        self.assertTrue(prompts["v12"].endswith(covered_prompt(seen[0][0])))
        self.assertEqual(histories["v4"], histories["v12"])

    def test_break_prompt_is_identical_in_both_arms(self) -> None:
        prompts = {}
        for variant in ("v4", "v12"):
            seen = []

            def actor(task: dict, text: str) -> str:
                seen.append(text)
                return simple_shot(task, text)

            play_game("break", BREAK_BASE, 0, variant, actor, simple_shot,
                      max_shots=1)
            self.assertEqual(len(seen), 1)
            prompts[variant] = seen[0]
        self.assertEqual(prompts["v4"], prompts["v12"])

    def test_staged_runtime_is_guarded_and_self_contained(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = stage_runtime(folder)
            self.assertEqual(len(runtime_digest(root)), 64)
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{root}:{root / 'physics_v2'}"
            result = subprocess.run(
                [sys.executable, "-c",
                 "from prompt_gate_v12.harness import guarded; "
                 "from prompt_gate_v12.openings import verify_openings; "
                 "guarded(); assert len(verify_openings()) == 50"],
                cwd=root, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_game_error_preserves_original_exception_and_closes_opponent(self) -> None:
        client = Mock()
        client.trajectories.create.return_value.tid = "test-trajectory"
        fixed = Mock()
        with (patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "test-key"}),
              patch("trajectory.Client", return_value=client),
              patch("prompt_gate_v12.harness.FrozenDeploymentOpponent",
                    return_value=fixed),
              patch("prompt_gate_v12.harness.play_game",
                    side_effect=ValueError("broken game"))):
            with self.assertRaisesRegex(ValueError, "broken game"):
                run("post", POST_BASE, 0, "v4")
        client.trajectories.complete.assert_called_once_with(
            "test-trajectory", termination_reason="ERROR")
        fixed.close.assert_called_once_with(success=False)

    def test_paired_report_requires_a_real_improvement_and_no_regressions(self) -> None:
        rows = [{"kind": kind, "seed": seed, "seat": seat, "variant": variant,
                 "reward": 1.0 if variant == "v12" else 0.0,
                 "ending": "eight_ball", "actor_fouls": 0,
                 "actor_called_pots": 1}
                for kind, seed, seat, variant in game_identities()]
        summary = paired_summary(rows, samples=1000)
        self.assertEqual(summary["racks"], 50)
        self.assertTrue(summary["predeclared_prompt_switch_gate"]["passed"])
        rows[1]["actor_fouls"] = 1
        summary = paired_summary(rows, samples=1000)
        self.assertFalse(summary["predeclared_prompt_switch_gate"]["passed"])
        with self.assertRaisesRegex(RuntimeError, "lacks all paired games"):
            paired_summary(rows[:-1], samples=1000)


class DiagnosticBatchTests(unittest.TestCase):
    def test_batch_audits_zero_then_submits_seven_with_one_budget_check(self) -> None:
        client = Mock()
        client.diagnostics.get_status.return_value = SimpleNamespace(status="pending")
        saved = {"diagnostics": {"0": {"id": "bmd_zero", "submitted": True}}}
        snapshots = []
        submitted_names = []

        def start(_client, task, **_kwargs):
            index = len(submitted_names) + 1
            submitted_names.append(task.name)
            self.assertTrue(saved["diagnostics"][str(index)]["submitted"])
            self.assertNotIn("id", saved["diagnostics"][str(index)])
            self.assertTrue(snapshots[-1]["diagnostics"][str(index)]["submitted"])
            return SimpleNamespace(benchmark_diagnostic_id=f"bmd_{index}")

        with (patch.object(launcher, "verify_source") as source,
              patch.object(launcher, "budget", return_value={"passes": True}) as budget,
              patch.object(launcher, "audit_diagnostic", return_value={"shots": 1}) as audit,
              patch.object(launcher, "stage_runtime", side_effect=lambda folder: Path(folder)),
              patch.object(launcher, "runtime_digest",
                           return_value=launcher.FROZEN_RUNTIME_SHA256),
              patch.object(launcher, "write_state",
                           side_effect=lambda value: snapshots.append(
                               json.loads(json.dumps(value)))),
              patch.object(launcher, "start_task_diagnostic", side_effect=start) as cloud):
            result = launcher.diagnose_batch(client, saved)

        source.assert_called_once_with(client)
        budget.assert_called_once_with(client)
        audit.assert_called_once_with(client, "bmd_zero", 0)
        self.assertEqual(cloud.call_count, 7)
        self.assertEqual(submitted_names,
                         [launcher.task_spec(*launcher.DIAGNOSTICS[index]).name
                          for index in range(1, 8)])
        self.assertEqual(len(snapshots), 14)
        self.assertEqual(set(result["diagnostics"]), {str(i) for i in range(8)})
        self.assertFalse(result["ready_for_upload"])

    def test_batch_reuses_receipts_and_audits_all_completed_cases(self) -> None:
        client = Mock()
        client.diagnostics.get_status.return_value = SimpleNamespace(status="completed")
        saved = {"diagnostics": {str(index): {"id": f"bmd_{index}",
                                               "submitted": True}
                                 for index in range(8)}}
        with (patch.object(launcher, "verify_source") as source,
              patch.object(launcher, "budget", return_value={"passes": True}) as budget,
              patch.object(launcher, "audit_diagnostic", return_value={"shots": 1}) as audit,
              patch.object(launcher, "stage_runtime", side_effect=lambda folder: Path(folder)),
              patch.object(launcher, "runtime_digest",
                           return_value=launcher.FROZEN_RUNTIME_SHA256),
              patch.object(launcher, "start_task_diagnostic") as cloud):
            result = launcher.diagnose_batch(client, saved)

        source.assert_called_once_with(client)
        budget.assert_called_once_with(client)
        cloud.assert_not_called()
        self.assertEqual(audit.call_args_list,
                         [unittest.mock.call(client, f"bmd_{index}", index)
                          for index in range(8)])
        self.assertTrue(result["ready_for_upload"])

    def test_batch_fails_closed_before_cloud_on_bad_zero_or_lost_receipt(self) -> None:
        client = Mock()
        saved = {"diagnostics": {"0": {"id": "bmd_zero"}}}
        with (patch.object(launcher, "verify_source"),
              patch.object(launcher, "budget") as budget,
              patch.object(launcher, "audit_diagnostic",
                           side_effect=RuntimeError("native replay failed")),
              patch.object(launcher, "start_task_diagnostic") as cloud):
            with self.assertRaisesRegex(RuntimeError, "native replay failed"):
                launcher.diagnose_batch(client, saved)
        budget.assert_not_called()
        cloud.assert_not_called()

        saved["diagnostics"]["4"] = {"submitted": True}
        with (patch.object(launcher, "verify_source"),
              patch.object(launcher, "budget") as budget,
              patch.object(launcher, "audit_diagnostic", return_value={"shots": 1}),
              patch.object(launcher, "start_task_diagnostic") as cloud):
            with self.assertRaisesRegex(RuntimeError, "receipt may be lost"):
                launcher.diagnose_batch(client, saved)
        budget.assert_not_called()
        cloud.assert_not_called()

    def test_batch_stops_after_a_failed_case(self) -> None:
        client = Mock()
        client.diagnostics.get_status.side_effect = [
            SimpleNamespace(status="pending"), SimpleNamespace(status="failed")]
        saved = {"diagnostics": {"0": {"id": "bmd_zero"}}}
        with (patch.object(launcher, "verify_source"),
              patch.object(launcher, "budget", return_value={"passes": True}),
              patch.object(launcher, "audit_diagnostic", return_value={"shots": 1}),
              patch.object(launcher, "stage_runtime", side_effect=lambda folder: Path(folder)),
              patch.object(launcher, "runtime_digest",
                           return_value=launcher.FROZEN_RUNTIME_SHA256),
              patch.object(launcher, "write_state"),
              patch.object(launcher, "start_task_diagnostic",
                           side_effect=[SimpleNamespace(benchmark_diagnostic_id="bmd_1"),
                                        SimpleNamespace(benchmark_diagnostic_id="bmd_2")]) as cloud):
            with self.assertRaisesRegex(RuntimeError, "Diagnostic 2 ended with failed"):
                launcher.diagnose_batch(client, saved)
        self.assertEqual(cloud.call_count, 2)
        self.assertNotIn("3", saved["diagnostics"])

    def test_definite_concurrency_rejection_remains_resumable(self) -> None:
        class FakeRateLimitError(Exception):
            pass

        saved = {"diagnostics": {}}
        snapshots = []
        with (patch.object(launcher, "RateLimitError", FakeRateLimitError),
              patch.object(launcher, "write_state",
                           side_effect=lambda value: snapshots.append(
                               json.loads(json.dumps(value)))),
              patch.object(launcher, "start_task_diagnostic",
                           side_effect=FakeRateLimitError(
                               "concurrency_limit_exceeded"))):
            with self.assertRaises(launcher.DiagnosticConcurrencyLimit):
                launcher.start_diagnostic(Mock(), saved, 1, Path("/tmp"))
        self.assertEqual(len(snapshots), 2)
        self.assertTrue(snapshots[0]["diagnostics"]["1"]["submitted"])
        self.assertFalse(saved["diagnostics"]["1"]["submitted"])
        self.assertNotIn("id", saved["diagnostics"]["1"])
        self.assertEqual(saved["diagnostics"]["1"]["last_error"],
                         "concurrency_limit_exceeded")


class PromptBudgetTests(unittest.TestCase):
    def test_unposted_sft_bills_and_existing_eval_allowances_fit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            receipt = Path(folder) / "batch1.json"
            receipt.write_text(json.dumps({"run_id": "trn_batch1"}))
            with (patch.object(launcher, "BATCH1_STATE", receipt),
                  patch.object(launcher, "posted_costs", return_value=(483.0069, {})),
                  patch.object(launcher.sft_fallback, "verify_run",
                               return_value=SimpleNamespace(status="succeeded")),
                  patch.object(launcher, "in_flight_runs", return_value=[])):
                result = launcher.budget(Mock())
        self.assertTrue(result["passes"])
        self.assertEqual(result["future_evaluation_reserve_usd"], 100)
        self.assertEqual(result["reserve_usd"], 325)
        self.assertEqual(result["batch4_unposted_allowance_usd"], 75)
        self.assertEqual(result["batch1_unposted_allowance_usd"], 20)
        self.assertAlmostEqual(result["arithmetic_headroom_usd"], 36.9931)

    def test_posted_sft_bills_replace_reserves_without_double_count(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            receipt = Path(folder) / "batch1.json"
            receipt.write_text(json.dumps({"run_id": "trn_batch1"}))
            costs = {launcher.BATCH4_RUN: 75.0, "trn_batch1": 20.0}
            with (patch.object(launcher, "BATCH1_STATE", receipt),
                  patch.object(launcher, "posted_costs", return_value=(600.0, costs)),
                  patch.object(launcher.sft_fallback, "verify_run",
                               return_value=SimpleNamespace(status="succeeded")),
                  patch.object(launcher, "in_flight_runs", return_value=[])):
                result = launcher.budget(Mock())
        self.assertTrue(result["passes"])
        self.assertEqual(result["additional_unposted_allowances_usd"], 0)
        self.assertEqual(result["arithmetic_headroom_usd"], 15)

    def test_partial_posting_and_exact_budget_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            receipt = Path(folder) / "batch1.json"
            receipt.write_text(json.dumps({"run_id": "trn_batch1"}))
            costs = {launcher.BATCH4_RUN: 25.0, "trn_batch1": 5.0}
            with (patch.object(launcher, "BATCH1_STATE", receipt),
                  patch.object(launcher, "posted_costs", return_value=(535.0, costs)),
                  patch.object(launcher.sft_fallback, "verify_run",
                               return_value=SimpleNamespace(status="succeeded")),
                  patch.object(launcher, "in_flight_runs", return_value=[])):
                result = launcher.budget(Mock())
            self.assertEqual(result["batch4_unposted_allowance_usd"], 50)
            self.assertEqual(result["batch1_unposted_allowance_usd"], 15)
            self.assertEqual(result["arithmetic_headroom_usd"], 15)
            with (patch.object(launcher, "BATCH1_STATE", receipt),
                  patch.object(launcher, "posted_costs", return_value=(550.01, costs)),
                  patch.object(launcher.sft_fallback, "verify_run",
                               return_value=SimpleNamespace(status="succeeded")),
                  patch.object(launcher, "in_flight_runs", return_value=[])):
                with self.assertRaisesRegex(RuntimeError, "cost gate failed"):
                    launcher.budget(Mock())

    def test_active_run_still_blocks_even_when_arithmetic_fits(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            receipt = Path(folder) / "batch1.json"
            receipt.write_text(json.dumps({"run_id": "trn_batch1"}))
            with (patch.object(launcher, "BATCH1_STATE", receipt),
                  patch.object(launcher, "posted_costs", return_value=(483.0, {})),
                  patch.object(launcher.sft_fallback, "verify_run",
                               return_value=SimpleNamespace(status="succeeded")),
                  patch.object(launcher, "in_flight_runs",
                               return_value=[{"id": "evr_busy", "status": "running"}])):
                with self.assertRaisesRegex(RuntimeError, "cost gate failed"):
                    launcher.budget(Mock())

    def test_pinned_dataset_sft_blocks_while_pending_or_running(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            receipt = Path(folder) / "batch1.json"
            receipt.write_text(json.dumps({"run_id": "trn_batch1"}))
            for status in ("pending", "running"):
                with self.subTest(status=status):
                    client = Mock()
                    with (patch.object(launcher, "BATCH1_STATE", receipt),
                          patch.object(launcher, "posted_costs",
                                       return_value=(483.0069, {})),
                          patch.object(launcher.sft_fallback, "verify_run",
                                       return_value=SimpleNamespace(status=status)) as verify,
                          patch.object(launcher, "in_flight_runs") as generic_scan):
                        with self.assertRaisesRegex(RuntimeError, "cost gate failed") as error:
                            launcher.budget(client)
                    verify.assert_called_once_with(client, "trn_batch1")
                    generic_scan.assert_not_called()
                    result = json.loads(str(error.exception).partition(": ")[2])
                    self.assertEqual(result["batch1_status"], status)
                    self.assertEqual(result["visible_inflight_runs"], [
                        {"kind": "sft", "id": "trn_batch1", "status": status}])
                    self.assertGreater(result["arithmetic_headroom_usd"], 0)


if __name__ == "__main__":
    unittest.main()
