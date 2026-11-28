"""Offline safety checks for the staged, paid v14 checkpoint gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hybrid_checkpoint_gate_v14_run as gate
from hybrid_checkpoint_gate_v14.harness import MODEL, PROJECT_ID


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class HybridCheckpointGateLauncherTests(unittest.TestCase):
    def test_plan_pins_disjoint_runtimes_and_protects_eval_envelope(self):
        plan = gate.plan()
        self.assertEqual(plan["games"], {"dev": 16, "confirm": 200})
        self.assertNotEqual(plan["runtime_sha256"]["dev"],
                            plan["runtime_sha256"]["confirm"])
        self.assertEqual(plan["reserved_for_gpt_claude_after_gate_caps_credits"], "31")
        self.assertTrue(plan["no_cloud_resource_created"])

    def test_candidate_requires_pilot_lineage_and_real_optimizer_step(self):
        pilot = {"pilot_id": gate.PILOT_ID, "project_id": PROJECT_ID,
                 "model": MODEL, "checkpoint_id": gate.STEP49_CHECKPOINT_ID,
                 "bench_id": "bm-pilot", "train_options_sha256": "options",
                 "pilot_request_options_sha256": "options"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.json"
            path.write_text(json.dumps(pilot))
            client = Mock()
            client.rl.runs.retrieve.return_value = SimpleNamespace(
                training_run_id=gate.PILOT_ID, status="running")
            client.rl.runs.progress.return_value = SimpleNamespace(completed_steps=4)
            checkpoint = SimpleNamespace(checkpoint_id="cpt-new",
                                         training_run_id=gate.PILOT_ID,
                                         base_model_slug=MODEL,
                                         is_deployable=True, step_index=3)
            client.rl.checkpoints.list.return_value = [checkpoint]
            client.rl.checkpoints.retrieve.return_value = checkpoint
            with (patch.object(gate, "PILOT_STATE", path),
                  patch.object(gate, "verify_existing_run") as verify):
                identity = gate.checked_candidate(client, {}, "cpt-new")
                self.assertEqual(identity["candidate_step"], 3)
                verify.assert_called_once()
                checkpoint.step_index = 0
                with self.assertRaisesRegex(RuntimeError, "optimizer update"):
                    gate.checked_candidate(client, {}, "cpt-new")
                checkpoint.step_index = 5
                with self.assertRaisesRegex(RuntimeError, "optimizer update"):
                    gate.checked_candidate(client, {}, "cpt-new")
                checkpoint.step_index = 3
                with self.assertRaisesRegex(RuntimeError, "outside the v4 pilot"):
                    gate.checked_candidate(client, {}, "cpt-other")
                with self.assertRaisesRegex(RuntimeError, "already pinned"):
                    gate.checked_candidate(client,
                                           {"candidate_checkpoint_id": "cpt-old"},
                                           "cpt-new")

    def test_budget_uses_bounded_development_snapshot_and_fresh_confirmation(self):
        quote = gate.budget_quote("542.04", now(), stage="submit-dev")
        self.assertEqual(quote["all_protected_holds_credits"], "509.3128")
        self.assertEqual(quote["uncommitted_after_holds_credits"], "32.7272")
        self.assertEqual(quote["wallet_mode"], "bounded_development_snapshot")
        self.assertLess(gate.projection("submit-confirm"),
                        gate.STAGE_CAPS["submit-confirm"])
        old = (datetime.now(timezone.utc)-timedelta(minutes=30)).isoformat()
        self.assertEqual(gate.budget_quote("542.04", old, stage="submit-dev")
                         ["wallet_mode"], "bounded_development_snapshot")
        self.assertEqual(gate.budget_quote("542.04", old, stage="upload-confirm")
                         ["wallet_mode"], "bounded_development_snapshot")
        with self.assertRaisesRegex(RuntimeError, "exact protected user snapshot"):
            gate.budget_quote("542.04", old, stage="submit-confirm")
        anchor = datetime.fromisoformat(gate.WALLET_ANCHOR_AT.replace("Z", "+00:00"))
        self.assertEqual(gate.budget_quote(
            "542.04", gate.WALLET_ANCHOR_AT, stage="submit-confirm",
            now=anchor + timedelta(minutes=50))["wallet_mode"],
            "bounded_confirmation_snapshot")
        with self.assertRaisesRegex(RuntimeError, "older than two hours"):
            gate.budget_quote("542.04", gate.WALLET_ANCHOR_AT,
                              stage="submit-confirm",
                              now=anchor + timedelta(hours=3))
        with self.assertRaisesRegex(RuntimeError, "one hour"):
            gate.budget_quote("542.04",
                              (datetime.now(timezone.utc)-timedelta(hours=2)).isoformat(),
                              stage="submit-dev")
        with self.assertRaisesRegex(RuntimeError, "protected holds"):
            gate.budget_quote("509.00", now(), stage="submit-dev")
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            gate.budget_quote("542.04", now(), stage="submit-confirm",
                              dev_bill="10")

    def test_dev_report_must_replay_and_pass_before_confirmation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dev-report.json"
            saved = {"candidate_checkpoint_id": "cpt-new",
                     "specs": {"dev": {"bench_id": "bm-dev",
                                        "cloud_runtime_content_hash": "cloud"}},
                     "evals": {"dev": {"eval_id": "evr-dev",
                                       "checkpoint_id": "cpt-new"}}}
            base = {"run_id": "evr-dev", "native_env_done": 16,
                    "failed_rollouts": 0,
                    "rows": [{"groups": ("solids", "stripes")}],
                    "promotion": {"candidate_score": 0.625,
                                  "seat_scores": {"0": 0.5, "1": 0.75},
                                  "cohort_scores": {"post": 0.75, "break": 0.5},
                                  "invalid_actor_shots": 0,
                                  "invalid_fixed_shots": 0,
                                  "candidate_foul_rate": 0.02,
                                  "fixed_foul_rate": 0.04}}
            with (patch.dict(gate.REPORT, {"dev": path}),
                  patch.object(gate, "uploaded_spec", return_value=("bm-dev", "cloud")),
                  patch.object(gate, "read_run", return_value=base) as native):
                report = gate.audited_dev(object(), saved)
                self.assertTrue(report["development_screen"]["passed"])
                native.assert_called_once_with(
                    unittest.mock.ANY, "bm-dev", "evr-dev", stage="dev",
                    candidate_checkpoint_id="cpt-new",
                    expected_runtime_hash="cloud")
                sha = gate._write_json(path, report)
                saved["reports"] = {"dev": {"sha256": sha}}
                self.assertEqual(gate.require_dev_pass(object(), saved), report)
                base["promotion"]["candidate_score"] = 0.375
                # A small development score is diagnostic, not promotion.
                self.assertTrue(gate.audited_dev(object(), saved)
                                ["development_screen"]["passed"])
                base["native_env_done"] = 15
                with self.assertRaisesRegex(RuntimeError, "screen"):
                    gate.require_dev_pass(object(), saved)

    def test_keys_pin_candidate_stage_and_runtime(self):
        key = gate.request_key("dev", "eval/bm", "cpt-A")
        self.assertEqual(key, gate.request_key("dev", "eval/bm", "cpt-A"))
        self.assertNotEqual(key, gate.request_key("confirm", "eval/bm", "cpt-A"))
        self.assertNotEqual(key, gate.request_key("dev", "eval/bm", "cpt-B"))

    def test_saved_eval_receipt_cannot_be_reused_for_another_candidate(self):
        client = Mock()
        saved = {"candidate_checkpoint_id": "cpt-new",
                 "specs": {"dev": {"bench_id": "bm-dev"}},
                 "evals": {"dev": {"eval_id": "evr-dev",
                                   "checkpoint_id": "cpt-new"}}}
        client.evals.runs.retrieve.return_value = SimpleNamespace(
            agent_id=PROJECT_ID, bench_id="bm-dev", base_model_slug=MODEL,
            parent_checkpoint_id="cpt-new", training_run_id=gate.PILOT_ID,
            deployment_id=None, options=SimpleNamespace(**gate.OPTIONS))
        gate.verify_existing_eval(client, saved, "dev")
        client.evals.runs.retrieve.return_value.parent_checkpoint_id = "cpt-other"
        with self.assertRaisesRegex(RuntimeError, "pinned checkpoint request"):
            gate.verify_existing_eval(client, saved, "dev")


if __name__ == "__main__":
    unittest.main()
