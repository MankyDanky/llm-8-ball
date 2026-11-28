"""Bound a previously user-reported Trajectory wallet while billing settles.

The 03:25 quote already includes charges posted by then. A later ledger read
is only a drift check: never subtract the complete ledger from the wallet.
This permits the user's requested detached cloud work without pretending an
old wallet quote is fresh. It is a planning guard, not a provider dollar stop.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from decision_v11_run import posted_costs
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from hybrid_continuation_gate_v16_run import checked_wallet as fresh_checked_wallet


SNAPSHOT_BALANCE = Decimal("536.38")
SNAPSHOT_AT = "2026-11-27T03:25:20Z"
# This posted-ledger read predates the quote, so its use overcounts drift.
POSTED_BASELINE = Decimal("494.1857396432")
MAX_AGE_SECONDS = 7200
DRIFT_ALLOWANCE = Decimal("15")


def checked_wallet(client, balance: object, checked_at: str | None, *,
                   first_gate_posted_bill: Decimal,
                   pilot_training_posted_bill: Decimal,
                   protected_floor: Decimal,
                   now: datetime | None = None) -> tuple[Decimal, str, Decimal]:
    """Return balance, truthful mode, and observed post-baseline ledger drift."""
    clock = now or datetime.now(timezone.utc)
    try:
        wallet = fresh_wallet(balance, checked_at, now=clock)
    except RuntimeError as exc:
        require(str(exc) == "Wallet balance must have been checked within 15 minutes",
                str(exc))
        require(checked_at == SNAPSHOT_AT and amount(balance) == SNAPSHOT_BALANCE,
                "Expired wallet quote is not the pinned user-reported snapshot")
        age = (clock - datetime.fromisoformat(SNAPSHOT_AT.replace("Z", "+00:00"))).total_seconds()
        require(-120 <= age <= MAX_AGE_SECONDS,
                "Protected wallet snapshot is older than two hours")
        require(SNAPSHOT_BALANCE >= protected_floor + DRIFT_ALLOWANCE,
                "Protected wallet lacks the 15-credit drift allowance above all holds")
        # The original pilot and game bills are already net of this quote.
        require(SNAPSHOT_BALANCE <= Decimal("542.04") -
                first_gate_posted_bill - pilot_training_posted_bill + Decimal("0.01"),
                "Protected wallet does not reflect the reconciled prior bills")
        ledger_total, _ = posted_costs(client)
        drift = amount(ledger_total) - POSTED_BASELINE
        require(Decimal(0) <= drift <= DRIFT_ALLOWANCE,
                "Posted ledger drift exceeded the protected snapshot allowance")
        return SNAPSHOT_BALANCE, "bounded_snapshot", drift
    # Fresh quotes retain every existing v16 reconciliation requirement.
    wallet = fresh_checked_wallet(
        wallet, checked_at, first_gate_posted_bill=first_gate_posted_bill,
        pilot_training_posted_bill=pilot_training_posted_bill, now=clock)
    require(wallet >= protected_floor,
            "Fresh wallet does not cover all current forward holds")
    return wallet, "fresh", Decimal(0)
