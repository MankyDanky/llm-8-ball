"""Offline lineage and retry checks for v9 test deployments."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import league_v9_deploy as deployer


def fixture():
    checkpoint = Obj(
        checkpoint_id="cpt_one", training_run_id="trn_one", step_index=5,
        base_model_slug=deployer.MODEL, is_deployable=True,
    )
    training = Obj(
        status="running", agent_id="agt_one", bench_id="bm_v9",
        base_model_slug=deployer.MODEL,
    )
    evaluation = Obj(
        training_run_id="trn_one", parent_checkpoint_id="cpt_one",
        step=5, deployment_id=None,
    )
    client = Obj(
        rl=Obj(
            runs=Obj(retrieve=Mock(return_value=training)),
            checkpoints=Obj(list=Mock(return_value=[checkpoint]),
                            retrieve=Mock(return_value=checkpoint)),
        ),
        evals=Obj(runs=Obj(retrieve=Mock(return_value=evaluation))),
        deployments=Obj(
            create=Mock(return_value=Obj(deployment_id="dpy_one")),
            retrieve=Mock(),
        ),
    )
    audited = Obj(summary={
        "games": 80, "racks": 40, "mean_reward": 0.516645,
        "wins": 42, "draws": 0, "losses": 38,
    })
    return client, training, checkpoint, evaluation, audited


class LeagueV9DeployTests(unittest.TestCase):
    def test_verify_exact_lineage_through_strict_native_report(self):
        client, _, _, _, audited = fixture()
        with (patch.object(deployer, "read_state",
                           return_value={"specs": {"manifest": "bm_v9"}}),
              patch.object(deployer, "project_id", return_value="agt_one"),
              patch.object(deployer, "read_run", return_value=audited) as audit):
            verified = deployer.verify_checkpoint(
                client, training_id="trn_one", checkpoint_id="cpt_one",
                eval_id="evr_one", bench_id="bm_v9", workers=2,
            )
        self.assertEqual((verified.checkpoint_id, verified.step_index,
                          verified.wins, verified.mean_reward),
                         ("cpt_one", 5, 42, 0.516645))
        self.assertEqual(client.rl.checkpoints.retrieve.call_args.kwargs,
                         {"step_index": 5})
        self.assertEqual(audit.call_args.kwargs, {
            "expected_bench_id": "bm_v9",
            "expected_checkpoint_id": "cpt_one",
            "expected_source_training_id": "trn_one",
            "expected_project_id": "agt_one",
            "expected_model": deployer.MODEL,
            "workers": 2,
        })
        client.deployments.create.assert_not_called()

    def test_wrong_lineage_or_failed_native_audit_cannot_deploy(self):
        for change, message in (
            (lambda c, t, cp, e: setattr(t, "base_model_slug", "other"),
             "Qwen model"),
            (lambda c, t, cp, e: setattr(cp, "is_deployable", False),
             "deployable weights"),
            (lambda c, t, cp, e: setattr(e, "step", 10),
             "direct checkpoint evaluation"),
            (lambda c, t, cp, e: setattr(e, "deployment_id", "dpy_other"),
             "direct checkpoint evaluation"),
        ):
            with self.subTest(message=message):
                client, training, checkpoint, evaluation, audited = fixture()
                change(client, training, checkpoint, evaluation)
                with (patch.object(deployer, "read_state",
                                   return_value={"specs": {"manifest": "bm_v9"}}),
                      patch.object(deployer, "project_id", return_value="agt_one"),
                      patch.object(deployer, "read_run", return_value=audited) as audit):
                    with self.assertRaisesRegex(RuntimeError, message):
                        deployer.verify_checkpoint(
                            client, training_id="trn_one", checkpoint_id="cpt_one",
                            eval_id="evr_one", bench_id="bm_v9",
                        )
                    audit.assert_not_called()
                client.deployments.create.assert_not_called()
        client, _, _, _, _ = fixture()
        with (patch.object(deployer, "read_state",
                           return_value={"specs": {"manifest": "bm_v9"}}),
              patch.object(deployer, "project_id", return_value="agt_one"),
              patch.object(deployer, "read_run",
                           side_effect=ValueError("non-ENV_DONE game"))):
            with self.assertRaisesRegex(ValueError, "non-ENV_DONE"):
                deployer.verify_checkpoint(
                    client, training_id="trn_one", checkpoint_id="cpt_one",
                    eval_id="evr_one", bench_id="bm_v9",
                )
        client.deployments.create.assert_not_called()

    def test_test_deployment_reuses_receipt_and_rejects_active_role(self):
        client, _, _, _, _ = fixture()
        verified = deployer.VerifiedCheckpoint(
            "trn_one", "evr_one", "bm_v9", "agt_one", "cpt_one", 5,
            deployer.MODEL, 0.516645, 42, 0, 38,
        )
        slug = deployer._receipt_fields(deployer._request(verified))["test_model_slug"]
        remote = Obj(
            deployment_id="dpy_one", agent_id="agt_one", checkpoint_id="cpt_one",
            checkpoint_step=5, base_model_slug=deployer.MODEL,
            test_model_slug=slug, role="test", is_active=False,
        )
        client.deployments.retrieve.return_value = remote
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(deployer, "STATE", Path(directory) / "receipt.json"):
                self.assertEqual(deployer.deploy(client, verified), "dpy_one")
                self.assertEqual(deployer.deploy(client, verified), "dpy_one")
                receipt = deployer._read_deploy_state()
                self.assertEqual(len(receipt["deployments"]), 1)
                self.assertEqual(next(iter(receipt["deployments"].values()))["deployment_id"],
                                 "dpy_one")
                remote.is_active = True
                with self.assertRaisesRegex(RuntimeError, "isolated test"):
                    deployer.deploy(client, verified)
        client.deployments.create.assert_called_once()
        self.assertEqual(client.deployments.create.call_args.kwargs["agent_id"],
                         "agt_one")
        self.assertEqual(client.deployments.create.call_args.kwargs["test_model_slug"],
                         slug)

    def test_retry_after_lost_receipt_uses_same_cloud_key(self):
        client, _, _, _, _ = fixture()
        verified = deployer.VerifiedCheckpoint(
            "trn_one", "evr_one", "bm_v9", "agt_one", "cpt_one", 5,
            deployer.MODEL, 0.516645, 42, 0, 38,
        )
        slug = deployer._receipt_fields(deployer._request(verified))["test_model_slug"]
        remote = Obj(
            deployment_id="dpy_one", agent_id="agt_one", checkpoint_id="cpt_one",
            checkpoint_step=5, base_model_slug=deployer.MODEL,
            test_model_slug=slug, role="test", is_active=False,
        )
        client.deployments.retrieve.side_effect = [
            RuntimeError("interrupted before local receipt"), remote,
        ]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(deployer, "STATE", Path(directory) / "receipt.json"):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    deployer.deploy(client, verified)
                self.assertNotIn(
                    "deployment_id",
                    next(iter(deployer._read_deploy_state()["deployments"].values())),
                )
                self.assertEqual(deployer.deploy(client, verified), "dpy_one")
        self.assertEqual(client.deployments.create.call_count, 2)
        self.assertEqual(client.deployments.create.call_args_list[0].kwargs,
                         client.deployments.create.call_args_list[1].kwargs)

    def test_short_slug_uses_new_key_and_preserves_rejected_reservation(self):
        client, _, _, _, _ = fixture()
        verified = deployer.VerifiedCheckpoint(
            "trn_one", "evr_one", "bm_v9", "agt_one", "cpt_one", 5,
            deployer.MODEL, 0.516645, 42, 0, 38,
        )
        request = deployer._request(verified)
        current = deployer._receipt_fields(request)
        legacy_request = {**request, "kind": deployer.LEGACY_KIND}
        legacy = deployer._receipt_fields(legacy_request)
        self.assertLessEqual(len(current["test_model_slug"]), 32)
        self.assertEqual(len(legacy["test_model_slug"]), 33)
        self.assertNotEqual(deployer._request_key(request),
                            deployer._request_key(legacy_request))
        self.assertNotEqual(current["idempotency_key"], legacy["idempotency_key"])
        client.deployments.retrieve.return_value = Obj(
            deployment_id="dpy_one", agent_id="agt_one", checkpoint_id="cpt_one",
            checkpoint_step=5, base_model_slug=deployer.MODEL,
            test_model_slug=current["test_model_slug"], role="test", is_active=False,
            status="DEPLOYING",
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(deployer, "STATE", Path(directory) / "receipt.json"):
                deployer._write_deploy_state({
                    "deployments": {deployer._request_key(legacy_request): legacy},
                })
                self.assertEqual(deployer.deploy(client, verified), "dpy_one")
                saved = deployer._read_deploy_state()["deployments"]
                self.assertEqual(len(saved), 2)
                self.assertNotIn("deployment_id", saved[deployer._request_key(legacy_request)])
                self.assertEqual(saved[deployer._request_key(request)]["deployment_id"],
                                 "dpy_one")
                output = StringIO()
                with redirect_stdout(output):
                    deployer.status(client, Obj(deployment=lambda _: "link"))
                self.assertIn("Abandoned invalid-slug request", output.getvalue())
        client.deployments.create.assert_called_once()
        self.assertEqual(client.deployments.create.call_args.kwargs["test_model_slug"],
                         current["test_model_slug"])
        self.assertEqual(client.deployments.create.call_args.kwargs["idempotency_key"],
                         current["idempotency_key"])


if __name__ == "__main__":
    unittest.main()
