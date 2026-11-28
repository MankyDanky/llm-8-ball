"""Offline guards for the v4 step-ten experimental continuation."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock, patch

import diverse_collection_v4_continuation as target


def screen():
    return {"spec_name": "eight-ball-diverse-postbreak-fullgame-hybrid-v4",
            "bench_id": "bm_test", "eval_id": "evr_test",
            "runtime_sha256": "runtime", "sample_report_sha256": "report"}


def pilot_client(*, checkpoint_step=10, metric_count=10, status="succeeded"):
    client = MagicMock()
    client.rl.runs.retrieve.return_value = Obj(
        training_run_id=target.PILOT_ID, status=status,
        agent_id=target.PROJECT_ID, bench_id="bm_test",
        base_model_slug=target.MODEL,
        parent_checkpoint_id=target.SOURCE_CHECKPOINT_ID,
        display_name="unused", options=Obj(**target.PILOT_OPTIONS))
    client.rl.runs.progress.return_value = Obj(completed_steps=10, total_steps=10)
    client.rl.runs.list_step_metrics.return_value = [
        Obj(step=i) for i in range(1, metric_count + 1)]
    client.rl.rewards.list_held_out_rewards.return_value = [
        Obj(step=i, round_completed=True, expected_samples=8,
            completed_samples=8, failed_samples=0, cancelled_samples=0)
        for i in (0, 5, 10)]
    cp = Obj(step_index=checkpoint_step, is_deployable=True,
             checkpoint_id=target.PILOT_STEP10_CHECKPOINT_ID,
             training_run_id=target.PILOT_ID,
             base_model_slug=target.MODEL)
    client.rl.checkpoints.list.return_value = [cp]
    client.rl.checkpoints.retrieve.return_value = cp
    client.trajectories.list.return_value = [
        Obj(status="completed") for _ in range(267)]
    return client


class ContinuationTests(unittest.TestCase):
    def test_plan_is_offline_and_finite(self):
        item = target.plan()
        self.assertEqual(item["steps"], 20)
        self.assertEqual(item["train_options"]["val_num_tasks"], 8)
        self.assertTrue(item["train_options"]["load_weights_only"])
        self.assertEqual(item["pilot_step10_checkpoint_id"],
                         target.PILOT_STEP10_CHECKPOINT_ID)
        self.assertTrue(item["no_cloud_resource_created"])

    def test_pilot_requires_ten_metrics_and_exact_checkpoint(self):
        receipt = {"pilot_id": target.PILOT_ID,
                   "pilot_request_options_sha256": "pilot_sha",
                   "train_options_sha256": "pilot_sha",
                   "checkpoint_id": target.SOURCE_CHECKPOINT_ID}
        with patch.object(target, "checked_pilot_state", return_value=receipt), \
             patch.object(target, "verify_pilot_run"):
            evidence = target.verify_pilot(pilot_client(), screen())
            self.assertEqual(evidence["pilot_optimizer_steps"], 10)
            with self.assertRaisesRegex(RuntimeError, "optimizer metrics"):
                target.verify_pilot(pilot_client(metric_count=9), screen())
            with self.assertRaisesRegex(RuntimeError, "checkpoint lineage"):
                target.verify_pilot(pilot_client(checkpoint_step=0), screen())
            with self.assertRaisesRegex(RuntimeError, "Pilot must have succeeded"):
                target.verify_pilot(pilot_client(status="running"), screen())

    def test_cost_projection_is_bounded_by_stage_cap(self):
        current = target.projection(Decimal("0.0009473119166666666"),
                                    Decimal("0.6554915731583333"), 267)
        self.assertTrue(current["passes"])
        self.assertLess(Decimal(current["projected_training_credits"]),
                        target.STAGE_CAP)
        expensive = target.projection(Decimal("0.01"), Decimal("0.655"), 267)
        self.assertFalse(expensive["passes"])

    def test_only_exact_protected_wallet_snapshot_can_age(self):
        anchor = datetime.fromisoformat(target.WALLET_ANCHOR_AT.replace("Z", "+00:00"))
        self.assertEqual(target.checked_wallet(
            target.WALLET_ANCHOR, target.WALLET_ANCHOR_AT,
            now=anchor + timedelta(minutes=30))[1], "bounded_user_snapshot")
        with self.assertRaisesRegex(RuntimeError, "exact protected user snapshot"):
            target.checked_wallet("541", target.WALLET_ANCHOR_AT,
                                  now=anchor + timedelta(minutes=30))
        with self.assertRaisesRegex(RuntimeError, "older than two hours"):
            target.checked_wallet(target.WALLET_ANCHOR, target.WALLET_ANCHOR_AT,
                                  now=anchor + timedelta(hours=3))

    def test_existing_run_must_have_exact_parent_and_options(self):
        item = Obj(agent_id=target.PROJECT_ID, bench_id="bm_test",
                   base_model_slug=target.MODEL,
                   parent_checkpoint_id=target.PILOT_STEP10_CHECKPOINT_ID,
                   display_name=target.display_name(screen()),
                   options=Obj(**target.TRAIN_OPTIONS))
        target.verify_continuation_run(item, screen())
        item.parent_checkpoint_id = target.SOURCE_CHECKPOINT_ID
        with self.assertRaisesRegex(RuntimeError, "differs"):
            target.verify_continuation_run(item, screen())

    def test_saved_identity_rejects_other_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(target, "STATE", Path(folder) / "receipt.json"):
            saved = target.identity(screen())
            saved["pilot_checkpoint_id"] = target.SOURCE_CHECKPOINT_ID
            target.write_state(saved)
            with self.assertRaisesRegex(RuntimeError, "pilot_checkpoint_id"):
                target.read_state(screen())

    def test_other_long_run_cannot_share_budget(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(target, "OTHER_LONG_STATE", Path(folder) / "other.json"):
            target.OTHER_LONG_STATE.write_text('{"training_run_id":"trn_other"}')
            with self.assertRaisesRegex(RuntimeError, "same 100-credit"):
                target.preflight(MagicMock(), screen(), "540", "2026-11-27T00:00:00Z")

    def test_watchdog_counts_all_trajectory_pages(self):
        client = MagicMock()
        client.rl.runs.retrieve.return_value = Obj(status="running")
        client.rl.runs.progress.return_value = Obj(completed_steps=1,
                                                    total_steps=20)
        client.trajectories.list.return_value.iter_pages.return_value = [
            Obj(items=[Obj(status="completed") for _ in range(3)]),
            Obj(items=[Obj(status="failed") for _ in range(2)]),
        ]
        with patch.object(target, "verify_continuation_run"), \
             patch.object(target, "posted_costs", return_value=(Decimal(0), {})), \
             patch.object(target, "TRAIN_ATTEMPT_ALLOWANCE", 4):
            result = target.watchdog_snapshot(client, screen(), "trn_test")
        self.assertEqual(result["attempted_training_rollouts"], 5)
        self.assertEqual(result["trajectory_statuses"],
                         {"completed": 3, "failed": 2})
        self.assertTrue(result["breached"])


if __name__ == "__main__":
    unittest.main()
