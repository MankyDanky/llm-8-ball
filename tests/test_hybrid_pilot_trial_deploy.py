"""Safety checks for the isolated pilot test deployment."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hybrid_pilot_trial_deploy as trial


def pilot() -> trial.VerifiedPilot:
    return trial.VerifiedPilot(trial.PILOT_STEP10_CHECKPOINT_ID, 10,
                               "evr-v14", "report-sha", 116, 84)


def deployment(receipt: dict, **changes) -> SimpleNamespace:
    record = SimpleNamespace(
        deployment_id="dpy-trial", agent_id=trial.PROJECT_ID,
        checkpoint_id=trial.PILOT_STEP10_CHECKPOINT_ID,
        checkpoint_step=10, base_model_slug=trial.MODEL,
        test_model_slug=receipt["test_model_slug"], role="test",
        is_active=False, status="PENDING",
    )
    for key, value in changes.items():
        setattr(record, key, value)
    return record


class PilotTrialDeploymentTests(unittest.TestCase):
    def test_only_exact_inactive_test_endpoint_is_accepted(self):
        receipt = trial._receipt(pilot())
        trial._verify_deployment(deployment(receipt), receipt)
        for changes in ({"checkpoint_id": "cpt-other"},
                        {"checkpoint_step": 9},
                        {"role": "production"},
                        {"is_active": True},
                        {"status": "FAILED"}):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                trial._verify_deployment(deployment(receipt, **changes), receipt)

    def test_trial_creation_is_idempotent_and_stays_pending_until_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "trial.json"
            receipt = trial._receipt(pilot())
            remote = deployment(receipt)
            client = Mock()
            client.deployments.create.return_value = SimpleNamespace(
                deployment_id="dpy-trial")
            client.deployments.retrieve.return_value = remote
            with (patch.object(trial, "STATE", state_path),
                  patch.object(trial, "fresh_wallet", return_value=Decimal("520")),
                  patch.object(trial, "protected_holds", return_value={
                      "total_forward_holds_credits": "511"}),
                  patch.object(trial, "require_reconciled_wallet") as reconcile):
                result = trial.deploy(client, pilot(), {}, "520", "fresh-utc")
                self.assertEqual(result[:2], ("dpy-trial", "PENDING"))
                reconcile.assert_called_once()
                client.deployments.create.assert_called_once_with(
                    checkpoint_id=trial.PILOT_STEP10_CHECKPOINT_ID,
                    test_model_slug=receipt["test_model_slug"],
                    agent_id=trial.PROJECT_ID,
                    idempotency_key=receipt["idempotency_key"])
                self.assertEqual(trial._read_state()["deployment_id"], "dpy-trial")
                trial.deploy(client, pilot(), {}, "520", "fresh-utc")
                client.deployments.create.assert_called_once()

    def test_budget_reconciliation_blocks_creation(self):
        client = Mock()
        with (patch.object(trial, "fresh_wallet", return_value=Decimal("520")),
              patch.object(trial, "protected_holds", return_value={
                  "total_forward_holds_credits": "511"}),
              patch.object(trial, "require_reconciled_wallet",
                           side_effect=RuntimeError("wallet predates stable bill"))):
            with self.assertRaisesRegex(RuntimeError, "predates stable bill"):
                trial.deploy(client, pilot(), {}, "520", "stale-utc")
            client.deployments.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
