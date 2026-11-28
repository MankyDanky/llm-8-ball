"""Read-only checks for the explicit v19 wallet-quote waiver."""

from __future__ import annotations

import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

import diverse_collection_v19_exploratory_run as runner


class WalletWaiverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.receipt = {
            "profile": "pilot-v14-4096", "parent_checkpoint_id": "cpt_test",
            "signal_eval_id": "evr_test", "signal_bench_id": "bm_test",
        }
        run = SimpleNamespace(status="completed", agent_id=runner.PROJECT_ID,
                              bench_id="bm_test", parent_checkpoint_id="cpt_test")
        progress = SimpleNamespace(terminal_rollouts=1608, total_rollouts=1608,
                                   remaining_rollouts=0,
                                   live=SimpleNamespace(scored_rollouts=1608,
                                                        failed_rollouts=0))
        self.client = SimpleNamespace(evals=SimpleNamespace(runs=SimpleNamespace(
            retrieve=Mock(return_value=run), progress=Mock(return_value=progress))))
        self.bills = (Decimal("495"), {
            "evr_test": Decimal("0"),
            runner.OLD_PILOT_ID: Decimal("0.6554915732"),
            runner.OLD_CONTINUATION_ID: Decimal("1.069059425"),
        })
        self.patches = [
            patch.object(runner, "read_receipt", return_value=self.receipt),
            patch.object(runner, "v17_parent", return_value={"profile": "pilot-v14-4096"}),
            patch.object(runner, "require_submission_ready"),
            patch.object(runner.budget_v16, "read_state", return_value={}),
            patch.object(runner.budget_v16, "reconciled_pilot_bill",
                         return_value=(Decimal("1.2051223135"), Decimal("0.6554915732"))),
            patch.object(runner, "posted_costs", return_value=self.bills),
        ]
        for item in self.patches:
            item.start()
        self.addCleanup(lambda: [item.stop() for item in reversed(self.patches)])

    def test_waiver_never_reads_old_wallet_and_retains_cost_checks(self) -> None:
        with patch.object(runner, "guarded_wallet", side_effect=AssertionError(
                "wallet quote accessed under waiver")):
            budget = runner.paid_preflight(self.client, None, None, wallet_waiver=True)
            runner._mutation_budget_check(self.client, None, None, budget,
                                          wallet_waiver=True)
        self.assertIsNone(budget["wallet_balance_credits"])
        self.assertIsNone(budget["headroom_after_forward_holds_credits"])
        self.assertIsNone(budget["wallet_checked_at"])
        self.assertIsNone(budget["posted_ledger_drift_since_snapshot_credits"])
        self.assertEqual(budget["wallet_mode"], "user_waived")
        self.assertTrue(budget["user_waived_wallet_quote"])
        self.assertLessEqual(Decimal(budget["stage_projection"]["projected_stage_credits"]),
                             runner.STAGE_CAP)
        with self.assertRaisesRegex(RuntimeError, "must not be combined"):
            runner.paid_preflight(self.client, "536.38", "2026-11-27T03:25:20Z",
                                  wallet_waiver=True)

    def test_default_path_still_checks_guarded_wallet(self) -> None:
        with patch.object(runner, "guarded_wallet", return_value=(
                Decimal("536.38"), "fresh", Decimal("0"))) as guard:
            budget = runner.paid_preflight(self.client, "536.38",
                                           "2026-11-27T05:19:00Z")
            runner._mutation_budget_check(self.client, "536.38",
                                          "2026-11-27T05:19:00Z", budget,
                                          wallet_waiver=False)
        self.assertEqual(guard.call_count, 3)
        self.assertFalse(budget["user_waived_wallet_quote"])
        self.assertEqual(budget["wallet_mode"], "fresh")
        self.assertEqual(budget["wallet_balance_credits"], "536.38")
        self.assertEqual(budget["headroom_after_forward_holds_credits"], "19.0672")


if __name__ == "__main__":
    unittest.main()
