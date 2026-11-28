"""Offline preflight tests for the separate continuation game gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hybrid_continuation_gate_v16_run as gate
import hybrid_checkpoint_gate_v14_run as earlier


class ContinuationGateLauncherTests(unittest.TestCase):
    def test_plan_has_fresh_sealed_runtime_and_conservative_cap(self):
        plan = gate.plan()
        self.assertEqual(plan["games"], {"dev": 16, "confirm": 200})
        self.assertNotEqual(plan["runtime_sha256"]["dev"],
                            plan["runtime_sha256"]["confirm"])
        self.assertEqual(plan["new_gate_cap_credits"], "66")
        self.assertEqual(plan["protected_non_evaluation_holds_credits"], "409.3128")
        self.assertEqual(plan["v5_screen_allowance_credits"], "2")
        self.assertEqual(plan["seeded_v5_mini_screen_hold_credits"], "2")
        self.assertEqual(plan["fresh_wallet_floor_credits"], "577.3128")
        self.assertEqual(
            plan["fresh_wallet_floor_after_stable_pilot_bill_credits"],
            "508.3128")
        self.assertEqual(plan["exact_live_protocol_game_gate_hold_credits"],
                         "66")
        self.assertTrue(plan["no_cloud_resource_created"])

    def test_selection_is_predeclared_heldout_best_with_step10_tie_break(self):
        receipt = {"training_run_id": gate.TRAIN_ID,
                   "project_id": gate.PROJECT_ID, "model": gate.MODEL,
                   "bench_id": "bm-training",
                   "pilot_checkpoint_id":
                       "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684",
                   "train_options_sha256": gate.options_sha256()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "continuation.json"
            path.write_text(json.dumps(receipt))
            client = Mock()
            client.rl.runs.retrieve.return_value = SimpleNamespace(
                training_run_id=gate.TRAIN_ID, status="succeeded")
            client.rl.runs.progress.return_value = SimpleNamespace(
                completed_steps=20, total_steps=20)
            client.rl.runs.list_step_metrics.return_value = [
                SimpleNamespace(step=step) for step in range(1, 21)]
            heldout = [SimpleNamespace(step=step, held_out_reward=reward,
                                       round_completed=True, expected_samples=8,
                                       completed_samples=8, failed_samples=0,
                                       cancelled_samples=0)
                       for step, reward in ((0, .45), (10, .7), (20, .6))]
            client.rl.rewards.list_held_out_rewards.return_value = heldout
            checkpoints = [SimpleNamespace(checkpoint_id=f"cpt-{step}",
                                           training_run_id=gate.TRAIN_ID,
                                           base_model_slug=gate.MODEL,
                                           is_deployable=True, step_index=step)
                           for step in (10, 20)]
            client.rl.checkpoints.list.return_value = checkpoints
            client.rl.checkpoints.retrieve.side_effect = lambda _run, *, step_index: (
                checkpoints[0] if step_index == 10 else checkpoints[1])
            with (patch.object(gate, "CONTINUATION_STATE", path),
                  patch.object(gate, "checked_state", return_value={"bench_id": "bm-training"}),
                  patch.object(gate, "verify_continuation_run")):
                selected = gate.checked_candidate(client, {}, "cpt-10")
                self.assertEqual(selected["candidate_step"], 10)
                with self.assertRaisesRegex(RuntimeError, "preselected"):
                    gate.checked_candidate(client, {}, "cpt-20")
                heldout[2].held_out_reward = .8
                selected = gate.checked_candidate(client, {}, "cpt-20")
                self.assertEqual(selected["candidate_step"], 20)
                heldout[1].held_out_reward = .8
                self.assertEqual(gate.checked_candidate(client, {}, "cpt-10")
                                 ["candidate_step"], 10)

    def test_reconciliation_needs_stable_posted_bill_and_fresh_wallet(self):
        now = datetime.now(timezone.utc)
        first = {"at": (now - timedelta(minutes=31)).isoformat(),
                 "pilot_training_run_id":
                     "trn_b07b1d247325418f84588877df4d80e2",
                 "pilot_training_posted_bill_credits": "0.66",
                 "first_gate_confirm_eval_id": "evr-first",
                 "first_gate_report_sha256": "sha",
                 "billed_resource_ids": {"dev": "evr-dev", "confirm": "evr-first"},
                 "posted_bills_credits": {"dev": "0.1", "confirm": "17.28"},
                 "first_gate_posted_bill_credits": "17.38"}
        saved = {}
        self.assertFalse(gate.record_pilot_bill(saved, first)["reconciled"])
        second = first | {"at": now.isoformat()}
        self.assertTrue(gate.record_pilot_bill(saved, second)["reconciled"])
        with patch.object(gate, "pilot_bill_snapshot", return_value=second):
            posted_bill, pilot_bill = gate.reconciled_pilot_bill(
                Mock(), saved, now=now)
        self.assertEqual(posted_bill, gate.Decimal("17.38"))
        self.assertEqual(pilot_bill, gate.Decimal("0.66"))
        # 524.00 is the wallet after both posted charges against the original
        # 542.04 snapshot. Do not deduct either posted charge again.
        quote = gate.budget_quote("524.00", now.isoformat(),
                                  stage="submit-confirm",
                                  first_gate_posted_bill=posted_bill,
                                  pilot_training_posted_bill=pilot_bill,
                                  now=now)
        self.assertEqual(quote["fresh_wallet_floor_credits"], "508.3128")
        self.assertEqual(quote["v5_screen_allowance_credits"], "2")
        self.assertEqual(quote["seeded_v5_mini_screen_hold_credits"], "2")
        self.assertEqual(quote["headroom_after_forward_reserves_credits"],
                         "15.6872")
        self.assertTrue(quote["first_gate_bill_already_net_of_fresh_wallet"])
        self.assertEqual(quote["anchor_less_posted_first_gate_bill_credits"],
                         "524.00")
        with self.assertRaisesRegex(RuntimeError, "has not reconciled"):
            gate.budget_quote("542.04", now.isoformat(),
                              stage="submit-confirm",
                              first_gate_posted_bill=posted_bill,
                              pilot_training_posted_bill=pilot_bill, now=now)
        with self.assertRaisesRegex(RuntimeError, "within 15 minutes"):
            gate.budget_quote("524.00", (now - timedelta(hours=1)).isoformat(),
                              stage="submit-confirm",
                              first_gate_posted_bill=posted_bill,
                              pilot_training_posted_bill=pilot_bill, now=now)
        changed = second | {"posted_bills_credits":
                            {"dev": "0.1", "confirm": "17.29"}}
        with patch.object(gate, "pilot_bill_snapshot", return_value=changed):
            with self.assertRaisesRegex(RuntimeError, "bill changed"):
                gate.reconciled_pilot_bill(Mock(), saved, now=now)
        self.assertFalse(gate.record_pilot_bill(saved, changed)["reconciled"])
        # A first gate bill above 32.7272 would exhaust the original anchor's
        # uncommitted amount, even after releasing its unused evaluation cap.
        with self.assertRaisesRegex(RuntimeError, "below 508.3128"):
            gate.checked_wallet("480", now.isoformat(),
                                first_gate_posted_bill=gate.Decimal("33"),
                                pilot_training_posted_bill=pilot_bill, now=now)
        with self.assertRaisesRegex(RuntimeError, "below 508.3128"):
            gate.checked_wallet("508", now.isoformat(),
                                first_gate_posted_bill=gate.Decimal("17.38"),
                                pilot_training_posted_bill=pilot_bill, now=now)

    def test_first_gate_bill_snapshot_needs_completed_native_report_and_posted_cost(self):
        state = {"candidate_checkpoint_id": "cpt-first",
                 "evals": {"dev": {"eval_id": "evr-dev"},
                           "confirm": {"eval_id": "evr-confirm"}},
                 "specs": {"confirm": {"bench_id": "bm-confirm"}},
                 "diagnostics": {}}
        report = {"run_id": "evr-confirm", "bench_id": "bm-confirm",
                  "candidate_checkpoint_id": "cpt-first",
                  "native_env_done": 200, "failed_rollouts": 0,
                  "rows": [{}] * 200, "promotion": {"games": 200}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first-report.json"
            sha = gate._write_json(path, report)
            state["reports"] = {"confirm": {"sha256": sha,
                                             "eval_id": "evr-confirm",
                                             "checkpoint_id": "cpt-first"}}
            client = Mock()
            client.evals.runs.retrieve.return_value = SimpleNamespace(
                status="completed", bench_id="bm-confirm",
                parent_checkpoint_id="cpt-first", total_rollouts=200)
            client.evals.runs.progress.return_value = SimpleNamespace(
                total_rollouts=200, terminal_rollouts=200,
                live=SimpleNamespace(scored_rollouts=200, failed_rollouts=0,
                                     cancelled_rollouts=0))
            client.rl.runs.retrieve.return_value = SimpleNamespace(
                training_run_id=earlier.PILOT_ID, status="succeeded")
            client.rl.runs.progress.return_value = SimpleNamespace(
                completed_steps=10, total_steps=10)
            with (patch.object(earlier, "read_state", return_value=state),
                  patch.dict(earlier.REPORT, {"confirm": path}),
                  patch.object(gate, "verify_pilot_run"),
                  patch.object(gate, "posted_costs", return_value=(
                      gate.Decimal("500"), {"evr-dev": "0.1",
                                            "evr-confirm": "17.28",
                                            earlier.PILOT_ID: "0.66"}))):
                snapshot = gate.pilot_bill_snapshot(client)
                self.assertEqual(snapshot["first_gate_posted_bill_credits"], "17.38")
                self.assertEqual(snapshot["pilot_training_posted_bill_credits"],
                                 "0.66")
                client.evals.runs.retrieve.return_value.status = "running"
                with self.assertRaisesRegex(RuntimeError, "not fully complete"):
                    gate.pilot_bill_snapshot(client)
                client.evals.runs.retrieve.return_value.status = "completed"
                report["native_env_done"] = 199
                gate._write_json(path, report)
                with self.assertRaisesRegex(RuntimeError, "complete pinned native"):
                    gate.pilot_bill_snapshot(client)


if __name__ == "__main__":
    unittest.main()
