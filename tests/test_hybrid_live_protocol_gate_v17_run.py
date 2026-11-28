"""Offline guard tests for the explicit v17 paid command runner."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock, patch

import hybrid_live_protocol_gate_v17_run as runner
from hybrid_live_protocol_gate_v17.harness import CANDIDATE_CHECKPOINT_ID


class LiveProtocolRunnerTests(unittest.TestCase):
    def test_plan_is_local_and_pins_exact_live_protocol(self) -> None:
        with patch.object(runner, "checked_client", side_effect=AssertionError(
                "plan must not connect to Trajectory")):
            plan = runner.plan()
        self.assertTrue(plan["no_cloud_resource_created"])
        self.assertEqual(plan["candidate_checkpoint_id"], CANDIDATE_CHECKPOINT_ID)
        self.assertEqual((plan["candidate_prompt"], plan["fixed_prompt"]),
                         ("prompt-v14", "league-v4"))
        self.assertEqual(plan["options"]["max_output_tokens_per_turn"], 4096)
        self.assertEqual(plan["games"], {"dev": 16, "confirm": 200})
        self.assertEqual(plan["total_gate_cap_credits"], "66")
        self.assertEqual(runner.GATE_CAP,
                         runner.budget_v16.LIVE_PROTOCOL_GATE_HOLD)

    def test_wrong_candidate_rejected_before_cloud_reads(self) -> None:
        client = Mock()
        with self.assertRaisesRegex(RuntimeError, "predeclared pilot step-10"):
            runner.checked_candidate(client, {}, "cpt_wrong")
        client.rl.runs.retrieve.assert_not_called()
        with (patch.object(sys, "argv", ["v17", "select", "--checkpoint-id",
                                            "cpt_wrong"]),
              patch.object(runner, "checked_client", side_effect=AssertionError(
                  "wrong checkpoint must not connect"))):
            with self.assertRaisesRegex(RuntimeError, "exact pinned pilot step-10"):
                runner.main()

    def test_missing_paid_flag_rejected_before_cloud_reads(self) -> None:
        with (patch.object(sys, "argv", ["v17", "diagnose", "--case", "post-0"]),
              patch.object(runner, "checked_client", side_effect=AssertionError(
                  "missing --paid must not connect"))):
            with self.assertRaisesRegex(RuntimeError, "explicit --paid"):
                runner.main()

    def test_projection_and_wallet_use_existing_v16_reserve(self) -> None:
        posted = {stage: Decimal(0) for stage in runner.STAGE_CAPS}
        with patch.object(runner.budget_v16, "checked_wallet",
                          return_value=Decimal("540")) as wallet:
            quote = runner.budget_quote(
                "540", "2026-11-27T03:00:00Z", stage="submit-confirm",
                first_gate_posted_bill=Decimal("1.31"),
                pilot_training_posted_bill=Decimal("0.65"),
                posted_bills=posted, dev_bill=Decimal("0.11"))
        wallet.assert_called_once()
        self.assertEqual(quote["total_gate_cap_credits"], "66")
        self.assertEqual(quote["other_v16_gate_reserved_credits"], "66")
        self.assertEqual(quote["wallet_mode"], "fresh")
        self.assertLessEqual(Decimal(quote["stage_projection_credits"]),
                             Decimal(quote["stage_cap_credits"]))
        with patch.object(runner.budget_v16, "checked_wallet",
                          return_value=Decimal("540")):
            with self.assertRaisesRegex(RuntimeError, "exceeds its preallocated"):
                runner.budget_quote(
                    "540", "2026-11-27T03:00:00Z", stage="submit-confirm",
                    first_gate_posted_bill=Decimal("1.31"),
                    pilot_training_posted_bill=Decimal("0.65"),
                    posted_bills=posted, dev_bill=Decimal("7"))

    def test_prior_bills_and_stale_wallet_fail_closed(self) -> None:
        with patch.object(runner.budget_v16, "read_state", return_value={
                "pilot_bill_observations": []}):
            with self.assertRaisesRegex(RuntimeError, "two stable snapshots"):
                runner.reconciled_prior_bills(Mock())
        now = datetime(2026, 11, 27, 3, 0, tzinfo=timezone.utc)
        with self.assertRaisesRegex(RuntimeError, "within 15 minutes"):
            runner.budget_v16.checked_wallet(
                "540", "2026-11-27T02:00:00Z",
                first_gate_posted_bill=Decimal("1.31"),
                pilot_training_posted_bill=Decimal("0.65"), now=now)
        self.assertEqual(runner.budget_v16.checked_wallet(
            "540", "2026-11-27T03:00:00Z",
            first_gate_posted_bill=Decimal("1.31"),
            pilot_training_posted_bill=Decimal("0.65"), now=now),
            Decimal("540"))

    def test_posted_stage_bill_overrun_fails_closed(self) -> None:
        saved = {"diagnostics": {"post-0": {"diagnostic_id": "diagnostic-id"}}}
        with patch.object(runner, "posted_costs", return_value=(
                Decimal("2.01"), {"diagnostic-id": Decimal("2.01")})):
            with self.assertRaisesRegex(RuntimeError, "exceeds its 2-credit cap"):
                runner.posted_gate_bills(Mock(), saved)

    def test_idempotency_keys_change_with_stage_and_operation(self) -> None:
        first = runner.request_key("dev", "upload", CANDIDATE_CHECKPOINT_ID)
        self.assertEqual(first, runner.request_key(
            "dev", "upload", CANDIDATE_CHECKPOINT_ID))
        self.assertNotEqual(first, runner.request_key(
            "confirm", "upload", CANDIDATE_CHECKPOINT_ID))
        self.assertNotEqual(first, runner.request_key(
            "dev", "eval", CANDIDATE_CHECKPOINT_ID))


if __name__ == "__main__":
    unittest.main()
