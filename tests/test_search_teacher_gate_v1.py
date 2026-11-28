"""Offline invariants for the 200-game search-teacher decision gate."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from trajectory import BenchmarkSpec
from trajectory.lib import DockerfileBuild
from trajectory.lib.benchmarks import _BenchmarkPackage

from search_teacher_gate_v1.report import summarize_matches
from search_teacher_gate_v1_run import (FROZEN_SHA256, GAME_COUNT,
                                        HISTORICAL_200_GAME_USD, RUNTIME,
                                        SPEC_NAME, budget_gate, prepare_runtime,
                                        task)


ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "search_teacher_gate_v1" / "local_scripted_rows.json"


class _Billing:
    def __init__(self, costs: dict[str, float]):
        self.items = [SimpleNamespace(run_id=run_id, cents=round(usd * 100))
                      for run_id, usd in costs.items()]

    def list_run_costs(self, *, limit: int, offset: int):
        return SimpleNamespace(items=self.items[offset:offset + limit],
                               total=len(self.items))


class SearchTeacherGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(ROWS.read_text())

    def test_frozen_runtime_and_exact_task_count(self):
        self.assertEqual(prepare_runtime(), FROZEN_SHA256)
        self.assertEqual(GAME_COUNT, 200)
        self.assertIn("--kind post --seed 2300000000 --qwen-seat 0",
                      task("post", 2_300_000_000, 0).run_command)
        self.assertIn("--kind break --seed 2400000000 --qwen-seat 1",
                      task("break", 2_400_000_000, 1).run_command)
        package = _BenchmarkPackage(
            BenchmarkSpec(name=SPEC_NAME, runtime=DockerfileBuild("Dockerfile"),
                          tasks=[task("post", 2_300_000_000, 0)]), RUNTIME)
        uploaded = [file.path for file in package.files()]
        self.assertEqual(len(uploaded), 28)
        self.assertIn(".dockerignore", uploaded)
        self.assertFalse(any(path.endswith(".pyc") for path in uploaded))

    def test_real_native_scripted_matches_pass_report(self):
        details = summarize_matches(self.rows)
        self.assertEqual(details["games"], 200)
        self.assertEqual(details["search_wins"], 129)
        self.assertEqual(details["qwen_wins"], 71)
        self.assertEqual(details["cohorts"]["post"]["games"], 100)
        self.assertEqual(details["cohorts"]["break"]["games"], 100)
        self.assertTrue(details["teacher_gate"]["passed"])

    def test_report_rejects_game_grade_or_opening_mismatch(self):
        wrong_grade = copy.deepcopy(self.rows)
        wrong_grade[0][0] = 1 - wrong_grade[0][0]
        with self.assertRaisesRegex(ValueError, "Native reward and winner disagree"):
            summarize_matches(wrong_grade)
        wrong_opening = copy.deepcopy(self.rows)
        wrong_opening[0][1]["opening_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Opening or search budget mismatch"):
            summarize_matches(wrong_opening)

    def test_budget_uses_posted_spend_and_threefold_margin(self):
        client = SimpleNamespace(billing=_Billing({"old": 480.29, "diag-a": 0.10,
                                                    "diag-b": 0.30}))
        saved = {"diagnostics": {"a": {"id": "diag-a"}, "b": {"id": "diag-b"}}}
        result = budget_gate(client, saved)
        self.assertEqual(result["posted_diagnostic_games"], 2)
        self.assertEqual(result["projected_eval_usd_with_3x_margin"], 180.0)
        self.assertTrue(result["passes"])
        self.assertGreater(result["projected_eval_usd_with_3x_margin"],
                           HISTORICAL_200_GAME_USD * 3)
        live_shape = SimpleNamespace(billing=_Billing({"evr-old": 480.73}))
        fallback = budget_gate(live_shape, saved)
        self.assertEqual(fallback["diagnostic_billing_status"],
                         "unavailable_in_run_costs")
        self.assertEqual(fallback["projected_eval_usd_with_3x_margin"], 52.14)
        rising_costs = SimpleNamespace(billing=_Billing({
            "evr_082271bc6c314fe5b2514f7d063398e5": 8.00,
            "evr_f21c9e275bdb42fb90af3ebe0820e2b7": 11.00,
        }))
        moving_floor = budget_gate(rising_costs, saved)
        self.assertEqual(moving_floor["historical_200_game_reference_usd"], 19.0)
        self.assertEqual(moving_floor["projected_eval_usd_with_3x_margin"], 57.0)
        client = SimpleNamespace(billing=_Billing({"old": 600.00, "diag-a": 0.30}))
        with self.assertRaisesRegex(RuntimeError, "budget failed"):
            budget_gate(client, saved)


if __name__ == "__main__":
    unittest.main()
