"""Offline checks for the guarded v5 longer-training launcher."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import diverse_collection_v5_long_run as long


def fresh() -> str:
    return datetime.now(timezone.utc).isoformat()


class V5LongRunTests(unittest.TestCase):
    def test_plan_is_offline_and_full_heldout_every_forty(self):
        value = long.plan()
        self.assertEqual((value["train_tasks"], value["test_tasks"],
                          value["steps"]), (6204, 312, 80))
        self.assertEqual(value["validation"]["full312"]["rollout_allowance"],
                         1872)
        self.assertEqual(long.options("full312")["val_interval_steps"], 40)
        self.assertTrue(value["no_cloud_resource_created"])
        self.assertFalse(value["provider_dollar_or_rollout_autostop"])

    def test_projection_prefers_full_and_reserves_fallback_eval(self):
        self.assertEqual(long.choose_mode(Decimal("0.001"))["mode"], "full312")
        sample = long.choose_mode(Decimal("0.0011"))
        self.assertEqual(sample["mode"], "sample64")
        self.assertEqual(sample["separate_stratified_eval_reserve_credits"], "3")
        self.assertLessEqual(Decimal(sample["combined_projection_credits"]),
                             Decimal("100"))
        with self.assertRaisesRegex(RuntimeError, "exceeds 100"):
            long.choose_mode(Decimal("0.0012"))

    def test_sampled_fallback_has_separate_balanced_checkpoint_set(self):
        rows = long.stratified64()
        self.assertEqual(len(rows), 64)
        self.assertEqual(len(set(rows)), 64)
        self.assertEqual(Counter(scenario for source, scenario, _ in rows
                                 if source == "v6"),
                         dict.fromkeys(long.V6_SCENARIOS, 4))
        self.assertEqual(Counter(scenario for source, scenario, _ in rows
                                 if source == "v1"),
                         {"safety": 2, "position": 2})
        self.assertEqual(len(long.stratified_spec().tasks), 64)
        self.assertEqual({task.split for task in long.stratified_spec().tasks},
                         {"test"})

    def test_screen_requires_exact_predeclared_eight_signals(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            saved = {"bench_id": "bm-screen", "eval_id": "evr-screen",
                     "cloud_runtime_content_hash": "cloud",
                     "runtime_sha256": "local"}
            report = {"version": "diverse-v5-native-screen-v1",
                      "bench_id": "bm-screen", "eval_id": "evr-screen",
                      "checkpoint_id": long.SOURCE_CHECKPOINT_ID,
                      "runtime_sha256": "local",
                      "cloud_runtime_content_hash": "cloud",
                      "summary": {"native_rollouts": 432,
                                  "gates": dict.fromkeys(long.SCREEN_GATES, True),
                                  "passes": True},
                      "rows": [{} for _ in range(432)]}

            def save():
                raw = json.dumps(report).encode()
                path.write_bytes(raw)
                saved["sample_report_sha256"] = long._sha(raw)

            save()
            with (patch.object(long, "checked_state", return_value=saved),
                  patch.object(long, "staged_digest", return_value="local"),
                  patch.object(long, "SCREEN_REPORT", path)):
                self.assertEqual(long.screen_identity()["bench_id"], "bm-screen")
                report["summary"]["gates"][next(iter(long.SCREEN_GATES))] = False
                report["summary"]["passes"] = False
                save()
                with self.assertRaisesRegex(RuntimeError, "eight-signal"):
                    long.screen_identity()
                report["summary"]["gates"].pop(next(iter(long.SCREEN_GATES)))
                report["summary"]["passes"] = True
                save()
                with self.assertRaisesRegex(RuntimeError, "eight-signal"):
                    long.screen_identity()

    def test_source_is_selected_only_after_completed_paired_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gate_path, report_path = root / "gate.json", root / "report.json"
            report = {"run_id": "evr-confirm", "bench_id": "bm-confirm",
                      "candidate_checkpoint_id": "cpt-pilot",
                      "runtime_content_hash": "physical-cloud",
                      "native_env_done": 200, "failed_rollouts": 0,
                      "rows": [{} for _ in range(200)]}
            gate = {"organization": long.ORG, "project_id": long.PROJECT_ID,
                    "pilot_id": long.PILOT_ID,
                    "step49_checkpoint_id": long.SOURCE_CHECKPOINT_ID,
                    "candidate_checkpoint_id": "cpt-pilot",
                    "specs": {"confirm": {"bench_id": "bm-confirm",
                                          "cloud_runtime_content_hash":
                                              "physical-cloud"}},
                    "reports": {"confirm": {"eval_id": "evr-confirm",
                                            "checkpoint_id": "cpt-pilot"}}}
            client = Mock()
            client.evals.runs.retrieve.return_value = SimpleNamespace(
                status="completed", agent_id=long.PROJECT_ID,
                bench_id="bm-confirm", base_model_slug=long.MODEL,
                parent_checkpoint_id="cpt-pilot",
                options=SimpleNamespace(**long.MATCH_OPTIONS))
            client.evals.runs.progress.return_value = SimpleNamespace(
                total_rollouts=200, terminal_rollouts=200, remaining_rollouts=0,
                live=SimpleNamespace(scored_rollouts=200, failed_rollouts=0))
            with (patch.object(long, "MATCH_STATE", gate_path),
                  patch.dict(long.MATCH_REPORT, {"confirm": report_path}),
                  patch.object(long, "checked_candidate") as checked,
                  patch.object(long, "source_checkpoint") as old_source,
                  patch.object(long, "promotion_summary") as summary):
                for passed in (True, False):
                    report["promotion"] = {
                        "predeclared_checkpoint_promotion_gate":
                            {"passed": passed}}
                    summary.return_value = report["promotion"]
                    raw = json.dumps(report).encode()
                    report_path.write_bytes(raw)
                    gate["reports"]["confirm"]["sha256"] = long._sha(raw)
                    gate_path.write_text(json.dumps(gate))
                    actual = long.verified_match_decision(client)
                    self.assertEqual(actual["v14_candidate_promoted"], passed)
                    self.assertEqual(actual["source_checkpoint_id"],
                                     "cpt-pilot" if passed else
                                     long.SOURCE_CHECKPOINT_ID)
                checked.assert_called_once()
                old_source.assert_called_once()

    def test_wallet_and_posttrain_bill_gate(self):
        cost = long.projection(Decimal("0.001"), "full312")
        self.assertEqual(long.budget_quote("542.04", fresh(), cost)
                         ["protected_holds_credits"], "509.3128")
        old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with self.assertRaisesRegex(RuntimeError, "15 minutes"):
            long.budget_quote("542.04", old, cost)
        with self.assertRaisesRegex(RuntimeError, "protected envelope"):
            long.budget_quote("500", fresh(), cost)
        client = Mock()
        with (patch.object(long, "final_checkpoint",
                           return_value=SimpleNamespace(checkpoint_id="cpt-final")),
              patch.object(long, "posted_costs",
                           return_value=(None, {"trn-final": Decimal("97.1")}))):
            with self.assertRaisesRegex(RuntimeError, "reserve"):
                long.stratified_budget(client, {"training_run_id": "trn-final"},
                                       "542.04", fresh())

    def test_watchdog_uses_observed_attempts_and_posted_bill(self):
        cost = long.projection(Decimal("0.0011"), "sample64")
        saved = {"training_run_id": "trn-v5", "bench_id": "bm-v5",
                 "validation_mode": "sample64", "budget": {
                     "v5_stage_projection": cost}}
        client = Mock()
        client.rl.runs.retrieve.return_value = SimpleNamespace(status="running")
        client.rl.runs.progress.return_value = SimpleNamespace(
            completed_steps=10, total_steps=80)
        client.trajectories.list.return_value = [
            SimpleNamespace(status="completed") for _ in range(20)]
        with (patch.object(long, "verify_existing_run"),
              patch.object(long, "posted_costs",
                           return_value=(None, {"trn-v5": Decimal("1")}))):
            result = long.watchdog(client, saved)
        self.assertEqual(result["observed_rollout_allowance"], 25984)
        self.assertEqual(result["observed_rollouts"], 20)
        self.assertFalse(result["breached"])
        self.assertFalse(result["provider_dollar_or_rollout_autostop"])


if __name__ == "__main__":
    unittest.main()
