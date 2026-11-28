"""Offline gates for the separate v4 post-break ten-step pilot launcher."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from diverse_collection_v4_pilot import (
    NOMINAL_TRAIN_ROLLOUTS, OPTIMIZER_ALLOWANCE, PILOT_CAP, PILOT_STEPS,
    REQUIRED_NATIVE_GATES, TRAIN_OPTIONS, TRAIN_ROLLOUT_ALLOWANCE,
    VALIDATION_ROLLOUT_ALLOWANCE, display_name, find_existing_run,
    pilot_projection, preflight, verify_native_report,
)
from diverse_collection_v4_screen import MODEL, PROJECT_ID
from decision_v11_run import SOURCE_CHECKPOINT_ID


def sample_fixture(path: Path) -> tuple[dict, dict]:
    report = {
        "version": "diverse-v4-postbreak-native-sample-v1",
        "bench_id": "bm_v4", "eval_id": "evr_v4",
        "checkpoint_id": SOURCE_CHECKPOINT_ID,
        "runtime_sha256": "local-sha", "cloud_runtime_content_hash": "cloud-sha",
        "summary": {"native_rollouts": 256,
                    "gates": {key: True for key in REQUIRED_NATIVE_GATES},
                    "passes": True},
        "rows": [{"trajectory_id": f"traj-{index}"} for index in range(256)],
        "v3_same_states_comparison": {"descriptive": True},
    }
    raw = (json.dumps(report, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    screen = {
        "bench_id": "bm_v4", "eval_id": "evr_v4",
        "runtime_sha256": "local-sha",
        "cloud_runtime_content_hash": "cloud-sha",
        "sample_report_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return report, screen


class V4PilotGateTests(unittest.TestCase):
    def test_finite_options_and_resampling_allowance(self):
        self.assertEqual(TRAIN_OPTIONS["algorithm"], "gspo")
        self.assertEqual(TRAIN_OPTIONS["num_steps"], PILOT_STEPS)
        self.assertEqual(TRAIN_OPTIONS["batch_size"], 2)
        self.assertEqual(TRAIN_OPTIONS["group_size"], 8)
        self.assertEqual(TRAIN_OPTIONS["temperature"], 1.0)
        self.assertEqual(TRAIN_OPTIONS["reasoning_effort"], "off")
        self.assertEqual(TRAIN_OPTIONS["val_num_tasks"], 8)
        self.assertEqual(TRAIN_OPTIONS["val_interval_steps"], 5)
        self.assertTrue(TRAIN_OPTIONS["load_weights_only"])
        self.assertEqual(NOMINAL_TRAIN_ROLLOUTS, 160)
        self.assertEqual(TRAIN_ROLLOUT_ALLOWANCE, 3200)
        self.assertEqual(VALIDATION_ROLLOUT_ALLOWANCE, 64)
        self.assertEqual(PILOT_CAP, 70)

    def test_posted_sample_and_diagnostic_bills_bound_pilot(self):
        diag = {"passes_sample_cap": True,
                "posted_diagnostic_total_credits": "0.002",
                "largest_diagnostic_bill_credits": "0.0005"}
        projected = pilot_projection(diag, "0.128")
        self.assertEqual(projected["estimated_pilot_credits"], "14.8960")
        self.assertTrue(projected["passes"])
        self.assertFalse(projected["provider_dollar_or_rollout_autostop"])
        self.assertEqual(OPTIMIZER_ALLOWANCE, 10)
        self.assertFalse(pilot_projection(diag, "2")["passes"])
        with self.assertRaisesRegex(RuntimeError, "Posted positive"):
            pilot_projection(diag, 0)
        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            pilot_projection(diag, "2.01")
        with self.assertRaisesRegex(RuntimeError, "diagnostic bills"):
            pilot_projection({**diag, "passes_sample_cap": False}, "0.128")
        with self.assertRaisesRegex(RuntimeError, "held allowance"):
            pilot_projection({**diag, "posted_diagnostic_total_credits": "9.01"},
                             "0.128")

    def test_native_report_requires_exact_hash_and_all_gates_and_fresh_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            report, screen = sample_fixture(path)
            fresh = {key: value for key, value in report.items()
                     if key != "v3_same_states_comparison"}
            client = object()
            with patch("diverse_collection_v4_pilot.sample_report",
                       return_value=fresh) as replay:
                self.assertEqual(verify_native_report(client, screen, path), fresh)
                replay.assert_called_once_with(client, "bm_v4", "evr_v4")
            report["summary"]["gates"]["useful_side_spin_in_two_train_one_test_state"] = False
            raw = (json.dumps(report, sort_keys=True) + "\n").encode()
            path.write_bytes(raw)
            screen["sample_report_sha256"] = hashlib.sha256(raw).hexdigest()
            with self.assertRaisesRegex(RuntimeError, "signal gates"):
                verify_native_report(object(), screen, path)
            report["summary"]["gates"]["useful_side_spin_in_two_train_one_test_state"] = True
            raw = (json.dumps(report, sort_keys=True) + "\n").encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                verify_native_report(object(), screen, path)
            screen["sample_report_sha256"] = hashlib.sha256(raw).hexdigest()
            altered = {key: value for key, value in report.items()
                       if key != "v3_same_states_comparison"}
            altered["rows"] = list(altered["rows"])
            altered["rows"][0] = {"trajectory_id": "provider-different"}
            with patch("diverse_collection_v4_pilot.sample_report",
                       return_value=altered):
                with self.assertRaisesRegex(RuntimeError, "physical replay differs"):
                    verify_native_report(object(), screen, path)

    def test_preflight_requires_fresh_wallet_and_posted_sample_bill(self):
        now = datetime.now(timezone.utc)
        checked = (now - timedelta(minutes=1)).isoformat()
        screen = {"bench_id": "bm_v4", "eval_id": "evr_v4",
                  "sample_report_sha256": "sha"}
        rows = [{"split": "train", "state_index": 1,
                 "eval_run_id": "diag_1"}]
        with (patch("diverse_collection_v4_pilot.verify_native_report"),
              patch("diverse_collection_v4_pilot.audit_all_diagnostics",
                    return_value={"rows": rows}),
              patch("diverse_collection_v4_pilot.diagnostic_pricing",
                    return_value={"passes_sample_cap": True,
                                  "posted_diagnostic_total_credits": "0.002",
                                  "largest_diagnostic_bill_credits": "0.0005"}),
              patch("diverse_collection_v4_pilot.posted_costs",
                    return_value=(0, {}))):
            with self.assertRaisesRegex(RuntimeError, "has not posted"):
                preflight(object(), screen, "542.04", checked)
            with self.assertRaisesRegex(RuntimeError, "15 minutes"):
                preflight(object(), screen, "542.04",
                          (now - timedelta(hours=1)).isoformat())
        with (patch("diverse_collection_v4_pilot.verify_native_report"),
              patch("diverse_collection_v4_pilot.audit_all_diagnostics",
                    return_value={"rows": rows}),
              patch("diverse_collection_v4_pilot.diagnostic_pricing",
                    return_value={"passes_sample_cap": True,
                                  "posted_diagnostic_total_credits": "0.002",
                                  "largest_diagnostic_bill_credits": "0.0005"}),
              patch("diverse_collection_v4_pilot.posted_costs",
                    return_value=(0, {"evr_v4": "0.128"}))):
            evidence = preflight(object(), screen, "542.04", checked)
        self.assertTrue(evidence["cost_projection"]["passes"])
        self.assertTrue(evidence["wallet_gate"]["passes"])

    def test_existing_run_is_detected_and_identity_checked(self):
        screen = {"bench_id": "bm_v4", "eval_id": "evr_v4"}
        run = SimpleNamespace(
            training_run_id="trn_existing", agent_id=PROJECT_ID,
            bench_id="bm_v4", base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            display_name=display_name("evr_v4"),
            options=SimpleNamespace(**TRAIN_OPTIONS),
        )
        client = SimpleNamespace(rl=SimpleNamespace(runs=SimpleNamespace(
            list=lambda *args, **kwargs: [run])))
        self.assertEqual(find_existing_run(client, screen), run)
        run.parent_checkpoint_id = "wrong"
        with self.assertRaisesRegex(RuntimeError, "differs"):
            find_existing_run(client, screen)
        run.parent_checkpoint_id = SOURCE_CHECKPOINT_ID
        client.rl.runs.list = lambda *args, **kwargs: [run, run]
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            find_existing_run(client, screen)


if __name__ == "__main__":
    unittest.main()
