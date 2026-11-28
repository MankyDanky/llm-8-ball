"""Keep the candidate game isolated from the live step-49 endpoint."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from play.launch_v4_step10_trial import (
    CHECKPOINT_ID, MODEL, ORG_KEY, PROJECT_ID, TRIAL_PORT,
    require_free_trial_port, verify_deployment,
)


class FakeClient:
    def __init__(self, **changes):
        self.record = SimpleNamespace(
            deployment_id="dpy_candidate", agent_id=PROJECT_ID,
            checkpoint_id=CHECKPOINT_ID, base_model_slug=MODEL,
            checkpoint_step=10, is_active=False,
            role="test", status="DEPLOYED", test_model_slug="trial-model",
        )
        for name, value in changes.items():
            setattr(self.record, name, value)
        self.organizations = SimpleNamespace(
            retrieve_current=lambda: {"organization_key": ORG_KEY}
        )
        self.deployments = SimpleNamespace(retrieve=lambda _deployment_id: self.record)


class Step10TrialLauncherTests(unittest.TestCase):
    def test_exact_candidate_test_endpoint_is_accepted(self) -> None:
        verify_deployment(FakeClient(), "dpy_candidate")

    def test_step49_or_wrong_role_cannot_be_accepted(self) -> None:
        for changes in (
            {"checkpoint_id": "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"},
            {"checkpoint_step": 49},
            {"is_active": True},
            {"role": "production"},
            {"status": "PENDING"},
            {"test_model_slug": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                verify_deployment(FakeClient(**changes), "dpy_candidate")

    def test_busy_trial_port_fails_before_server_start(self) -> None:
        with patch("play.launch_v4_step10_trial.socket.socket") as socket_factory:
            socket_factory.return_value.__enter__.return_value.connect_ex.return_value = 0
            with self.assertRaisesRegex(RuntimeError, str(TRIAL_PORT)):
                require_free_trial_port()


if __name__ == "__main__":
    unittest.main()
