"""Offline safety checks for the one-command v19 play lifecycle."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
from trajectory import NotFoundError

from play import model_control as control


def record(deployment_id=control.EXISTING_DEPLOYMENT_ID, **changes):
    values = dict(deployment_id=deployment_id, agent_id=control.PROJECT_ID,
                  checkpoint_id=control.CHECKPOINT_ID,
                  checkpoint_step=control.CHECKPOINT_STEP,
                  base_model_slug=control.MODEL, role="test", is_active=False,
                  status="DEPLOYED", test_model_slug="eb19-ext-81b7ea9d601b")
    values.update(changes)
    return SimpleNamespace(**values)


class FakeDeployments:
    def __init__(self, *records):
        self.records = {item.deployment_id: item for item in records}
        self.creates = []
        self.deletes = []
        self.fail_first_create = False

    def retrieve(self, deployment_id):
        if deployment_id not in self.records:
            response = httpx2.Response(
                404, request=httpx2.Request("GET", "https://api.trajectory.ai/test"))
            raise NotFoundError(response, {"error": "not found"})
        return self.records[deployment_id]

    def list(self, **_kwargs):
        return SimpleNamespace(items=list(self.records.values()),
                               has_more=False, next_cursor=None)

    def create(self, **kwargs):
        self.creates.append(kwargs)
        if self.fail_first_create and len(self.creates) == 1:
            raise TimeoutError("response lost")
        deployment_id = "dpy_created"
        self.records[deployment_id] = record(
            deployment_id, status="PENDING",
            test_model_slug=kwargs["test_model_slug"])
        return SimpleNamespace(deployment_id=deployment_id)

    def delete(self, deployment_id):
        self.deletes.append(deployment_id)
        self.records[deployment_id].status = "CANCELLED"
        return SimpleNamespace(deployment_id=deployment_id, row_deleted=True)


class FakeClient:
    def __init__(self, *deployments, organization=control.ORG):
        self.organizations = SimpleNamespace(
            retrieve_current=lambda: {"organization_key": organization})
        self.rl = SimpleNamespace(
            runs=SimpleNamespace(retrieve=lambda _id: SimpleNamespace(
                status="succeeded", agent_id=control.PROJECT_ID,
                base_model_slug=control.MODEL)),
            checkpoints=SimpleNamespace(retrieve=lambda _id, step_index: SimpleNamespace(
                checkpoint_id=control.CHECKPOINT_ID,
                training_run_id=control.TRAIN_RUN_ID, step_index=step_index,
                base_model_slug=control.MODEL, is_deployable=True)))
        self.deployments = FakeDeployments(*deployments)
        self.evals = SimpleNamespace(runs=SimpleNamespace(
            retrieve=lambda _id: SimpleNamespace(status="running")))


class PlayModelControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        for name, path in (("STATE", root / "state.json"),
                           ("LOCK", root / "state.lock"),
                           ("EXTERNAL_STATE", root / "external.json")):
            patcher = patch.object(control, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_pinned_run_checkpoint_and_organization(self):
        control.checked_client(FakeClient())
        with self.assertRaisesRegex(RuntimeError, "sf-hackathon"):
            control.checked_client(FakeClient(organization="another-org"))

    def test_only_exact_unpromoted_test_endpoint_is_accepted(self):
        control.verify_deployment(record(), control.EXISTING_DEPLOYMENT_ID,
                                  ready=True)
        for changes in ({"checkpoint_id": "cpt_other"},
                        {"checkpoint_step": 10},
                        {"role": "production"},
                        {"is_active": True},
                        {"base_model_slug": "different"},
                        {"test_model_slug": None}):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                control.verify_deployment(record(**changes),
                                          control.EXISTING_DEPLOYMENT_ID)
        with self.assertRaises(RuntimeError):
            control.verify_deployment(record(status="DEPLOYING"),
                                      control.EXISTING_DEPLOYMENT_ID, ready=True)

    def test_existing_deployment_is_adopted_without_create(self):
        client = FakeClient(record())
        state = control.read_state()
        deployment = control.create_or_reuse(client, state)
        self.assertEqual(deployment.deployment_id, control.EXISTING_DEPLOYMENT_ID)
        self.assertEqual(client.deployments.creates, [])
        self.assertEqual(control.read_state()["deployment"]["deployment_id"],
                         control.EXISTING_DEPLOYMENT_ID)

    def test_lost_receipt_recovers_listed_deployment(self):
        other = record("dpy_other_exact_test")
        client = FakeClient(other)
        state = control.read_state()
        deployment = control.create_or_reuse(client, state)
        self.assertEqual(deployment.deployment_id, other.deployment_id)
        self.assertEqual(client.deployments.creates, [])

    def test_create_timeout_retries_same_idempotency_key(self):
        client = FakeClient()
        client.deployments.fail_first_create = True
        state = control.read_state()
        with self.assertRaises(TimeoutError):
            control.create_or_reuse(client, state)
        first = control.read_state()["create_attempt"]
        deployment = control.create_or_reuse(client, control.read_state())
        self.assertEqual(deployment.deployment_id, "dpy_created")
        self.assertEqual(len(client.deployments.creates), 2)
        self.assertEqual(client.deployments.creates[0]["idempotency_key"],
                         client.deployments.creates[1]["idempotency_key"])
        self.assertEqual(client.deployments.creates[0]["idempotency_key"],
                         first["idempotency_key"])
        self.assertNotIn("create_attempt", control.read_state())

    def test_stop_deletes_exact_test_only_and_next_start_can_redeploy(self):
        client = FakeClient(record())
        with patch.object(control, "stop_local_listener") as stop_local:
            control.stop(client)
        stop_local.assert_called_once_with(control.EXISTING_DEPLOYMENT_ID)
        self.assertEqual(client.deployments.deletes,
                         [control.EXISTING_DEPLOYMENT_ID])
        state = control.read_state()
        self.assertEqual(state["generation"], 1)
        self.assertNotIn("deployment", state)
        replacement = control.create_or_reuse(client, state)
        self.assertEqual(replacement.deployment_id, "dpy_created")
        self.assertNotEqual(client.deployments.creates[0]["test_model_slug"],
                            record().test_model_slug)

    def test_stop_refuses_live_external_evaluation(self):
        control.EXTERNAL_STATE.write_text(json.dumps({
            "candidate_deployment": {"deployment_id": control.EXISTING_DEPLOYMENT_ID},
            "stages": {"dev": {"evals": {"claude": "evr_running"}}}}))
        client = FakeClient(record())
        with patch.object(control, "stop_local_listener") as stop_local:
            with self.assertRaisesRegex(RuntimeError, "still uses"):
                control.stop(client)
        stop_local.assert_not_called()
        self.assertEqual(client.deployments.deletes, [])

    def test_unrelated_listener_is_never_killed(self):
        with patch.object(control, "listener_pids", return_value=[4321]), \
             patch.object(control, "port_is_busy", return_value=True), \
             patch.object(control, "process_identity",
                          return_value=("today", "python another_app.py")), \
             patch.object(control.os, "kill") as kill:
            with self.assertRaisesRegex(RuntimeError, "another process"):
                control.stop_local_listener(control.EXISTING_DEPLOYMENT_ID)
        kill.assert_not_called()

    def test_server_command_keeps_full_control_and_training_prompt(self):
        command = control.server_command(control.EXISTING_DEPLOYMENT_ID)
        self.assertIn(str(control.ROOT / "play" / "server.py"), command)
        self.assertEqual(command[command.index("--shot-spec") + 1], "v3")
        self.assertEqual(command[command.index("--bot-prompt") + 1], "prompt-v14")
        self.assertEqual(command[command.index("--deployment-id") + 1],
                         control.EXISTING_DEPLOYMENT_ID)

    def test_start_adopts_matching_existing_listener_without_creating(self):
        client = FakeClient(record())
        command = (".venv/bin/python play/server.py --port 8769 "
                   f"--deployment-id {control.EXISTING_DEPLOYMENT_ID} "
                   "--shot-spec v3 --bot-prompt prompt-v14")
        with patch.object(control, "port_is_busy", return_value=True), \
             patch.object(control, "listener_pids", return_value=[8494]), \
             patch.object(control, "process_identity",
                          return_value=("Thu Nov 26 22:33:29 2026", command)), \
             patch.object(control.subprocess, "Popen") as spawn:
            control.start(client, open_browser=False)
        spawn.assert_not_called()
        self.assertEqual(client.deployments.creates, [])
        self.assertEqual(control.read_state()["server"]["pid"], 8494)


if __name__ == "__main__":
    unittest.main()
