from datetime import datetime, timezone
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

import trajectory_wallet_snapshot_v18 as wallet


class ProtectedWalletTests(TestCase):
    def setUp(self):
        self.kw = {"first_gate_posted_bill": Decimal("1.3155785999"),
                   "pilot_training_posted_bill": Decimal("0.6554915732"),
                   "protected_floor": Decimal("517.3128"),
                   "now": datetime(2026, 11, 27, 3, 50, tzinfo=timezone.utc)}

    def test_pinned_quote_accepts_small_posted_drift_truthfully(self):
        with patch.object(wallet, "posted_costs", return_value=(
                Decimal("494.33991676645"), {})):
            balance, mode, drift = wallet.checked_wallet(
                object(), "536.38", wallet.SNAPSHOT_AT, **self.kw)
        self.assertEqual(balance, Decimal("536.38"))
        self.assertEqual(mode, "bounded_snapshot")
        self.assertEqual(drift, Decimal("0.15417712325"))

    def test_pinned_quote_rejects_excess_drift(self):
        with patch.object(wallet, "posted_costs", return_value=(
                wallet.POSTED_BASELINE + Decimal("15.01"), {})):
            with self.assertRaisesRegex(RuntimeError, "drift exceeded"):
                wallet.checked_wallet(object(), "536.38", wallet.SNAPSHOT_AT,
                                      **self.kw)

    def test_other_old_quote_is_not_pinned(self):
        with self.assertRaisesRegex(RuntimeError, "not the pinned"):
            wallet.checked_wallet(object(), "536.38", "2026-11-27T03:24:20Z",
                                  **self.kw)

    def test_fresh_quote_retains_reconciliation(self):
        with patch.object(wallet, "fresh_checked_wallet",
                          return_value=Decimal("536")) as checked:
            balance, mode, drift = wallet.checked_wallet(
                object(), "536", "2026-11-27T03:49:00Z", **self.kw)
        self.assertEqual((balance, mode, drift),
                         (Decimal("536"), "fresh", Decimal(0)))
        checked.assert_called_once()
