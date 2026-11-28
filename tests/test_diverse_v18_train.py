"""Focused offline gates for the v18 finite full-control trainer."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import diverse_collection_v18_train_run as runner
from diverse_collection_v18_signal.manifest import rows_for as signal_rows
from diverse_collection_v18_train import selection
from diverse_collection_v18_train.reward_alignment import _checked_replay, select_pairs
from diverse_collection_v18_train.spec import build_spec


class V18TrainTests(unittest.TestCase):
    def test_v17_experimental_parent_keeps_failed_promotion_explicit(self):
        path = runner.ROOT / "hybrid_live_protocol_gate_v17_confirm_report.json"
        report = json.loads(path.read_text())
        promotion = report["promotion"]
        self.assertFalse(promotion["predeclared_checkpoint_promotion_gate"]["passed"])
        gate = runner.experimental_parent_gate(promotion)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["candidate_score"], .745)
        self.assertEqual(gate["candidate_foul_rate_gap"], .02218)
        weaker = json.loads(json.dumps(promotion))
        weaker["candidate_score"] = .69
        self.assertFalse(runner.experimental_parent_gate(weaker)["passed"])
        run = SimpleNamespace(status="completed", agent_id=runner.PROJECT_ID,
                              parent_checkpoint_id=runner.CANDIDATE_CHECKPOINT_ID)
        progress = SimpleNamespace(total_rollouts=200, terminal_rollouts=200,
                                   remaining_rollouts=0,
                                   live=SimpleNamespace(scored_rollouts=200,
                                                        failed_rollouts=0))
        client = SimpleNamespace(evals=SimpleNamespace(runs=SimpleNamespace(
            retrieve=lambda _eval: run, progress=lambda _eval: progress)))
        state = {"reports": {"confirm": {
            "sha256": runner._sha(path.read_bytes()),
            "eval_id": report["run_id"],
            "checkpoint_id": runner.CANDIDATE_CHECKPOINT_ID}}}
        with patch.object(runner, "read_v17_state", return_value=state), \
             patch.object(runner, "promotion_summary", return_value=promotion), \
             patch("hybrid_checkpoint_gate_v14_run.checked_candidate"), \
             patch.object(runner, "source_checkpoint"):
            parent = runner.v17_parent(client)
        self.assertEqual(parent["profile"], "pilot-v14-4096")
        self.assertEqual(parent["selected_live_profile"], "step49-league-v4-4096")
        self.assertTrue(parent["v17_experimental_training_parent"])
        self.assertFalse(parent["v17_candidate_promoted"])

    def test_plan_is_offline_finite_and_preserves_4096_token_shot(self):
        with patch.object(runner, "checked_client", side_effect=AssertionError("network")):
            value = runner.plan()
        self.assertEqual((value["unique_train_states"],
                          value["unique_development_states"]), (474, 72))
        self.assertEqual((value["nominal_train_rollouts"],
                          value["allowed_attempts_for_budget_projection"]),
                         (1280, 12800))
        self.assertEqual(value["options"]["max_output_tokens_per_turn"], 4096)
        self.assertEqual(value["options"]["algorithm"], "gspo")
        self.assertFalse(value["provider_dollar_or_rollout_autostop"])
        self.assertTrue(value["no_cloud_resource_created"])

    def test_public_curriculum_has_disjoint_racks_and_screened_tables(self):
        value = selection.generate_manifest()
        rows = value["rows"]
        self.assertEqual(len(rows), 546)
        self.assertEqual(len({row["rack_seed"] for row in rows}), 546)
        self.assertEqual(len({row["geometry_sha256"] for row in rows}), 546)
        self.assertEqual(Counter((row["split"], row["role"]) for row in rows),
                         {("train", "hard"): 300, ("train", "anchor"): 150,
                          ("train", "rare"): 24,
                          ("test", "development"): 72})
        screened = {(row["split"], row["source"], row["source_task_id"])
                    for row in signal_rows("full1608")}
        self.assertEqual({(row["split"], row["source"], row["source_task_id"])
                          for row in rows if row["from_signal_screen"]}, screened)
        self.assertEqual(value["sealed_300_state_eval"],
                         "requires_new_disjoint_test_racks")
        with patch.object(runner, "manifest", return_value=value):
            diagnostic_rows = runner._diagnostic_rows()
        self.assertEqual(set(diagnostic_rows),
                         {f"{source}:{scenario}" for source, scenario in
                          runner.DIAGNOSTIC_SCENARIOS})
        self.assertEqual(len({row["state_sha256"] for row in diagnostic_rows.values()}),
                         runner.DIAGNOSTIC_ATTEMPT_ALLOWANCE)

    def test_frozen_repeat_rule_does_not_limit_actions(self):
        signal = signal_rows("full1608")
        summary = {"native_rollouts": 1608, "prompt_groups": 201,
                   "signal_gates_pass": True, "gates": {"physical": True},
                   "per_state": [{**row, "eligible_joint_signal": True}
                                 for row in signal]}
        qualified = selection.qualified_from_signal(summary)
        self.assertEqual(len(qualified), 99)
        value = selection.generate_manifest(qualified)
        self.assertEqual(sum(row["repeats"] for row in value["rows"]
                             if row["split"] == "train"), 672)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(json.dumps(value, sort_keys=True) + "\n")
            with patch.object(selection, "MANIFEST_PATH", path):
                selection.manifest.cache_clear()
                spec = build_spec("pilot-v14-4096")
                self.assertEqual(Counter(task.split for task in spec.tasks),
                                 {"train": 672, "test": 72})
                self.assertTrue(all("v3-full-control" in task.tags
                                    for task in spec.tasks))
            selection.manifest.cache_clear()

    def test_projection_and_missing_gate_fail_closed(self):
        value = runner.projected_cost(Decimal("0.0009473119166666666"),
                                      Decimal("0.002455"))
        self.assertLessEqual(Decimal(value["projected_stage_credits"]), Decimal("50"))
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            runner.projected_cost(Decimal("0.001"), Decimal("0.004"))
        with patch.object(runner, "read_receipt", side_effect=RuntimeError("unsealed")):
            with self.assertRaisesRegex(RuntimeError, "unsealed"):
                runner.paid_preflight(None, "536.38", "2026-11-27T03:25:20+00:00")

    def test_completed_screen_can_use_reserved_hold_while_bill_posts(self):
        eval_id = "evr_native_screen"
        receipt = {"profile": "step49-league-v4-4096",
                   "signal_eval_id": eval_id,
                   "signal_bench_id": "bnch_v18",
                   "parent_checkpoint_id": "ckpt_parent"}
        run = SimpleNamespace(status="completed", agent_id=runner.PROJECT_ID,
                              bench_id="bnch_v18", parent_checkpoint_id="ckpt_parent")
        live = SimpleNamespace(scored_rollouts=1608, failed_rollouts=0)
        progress = SimpleNamespace(terminal_rollouts=1608, total_rollouts=1608,
                                   remaining_rollouts=0, live=live)
        client = SimpleNamespace(evals=SimpleNamespace(runs=SimpleNamespace(
            retrieve=lambda _eval: run, progress=lambda _eval: progress)))
        bills = {runner.OLD_PILOT_ID: Decimal("0.6554915732"),
                 runner.OLD_CONTINUATION_ID: Decimal("1.069")}
        with patch.object(runner, "read_receipt", return_value=receipt), \
             patch.object(runner, "v17_parent", return_value=receipt), \
             patch.object(runner, "require_submission_ready"), \
             patch.object(runner.budget_v16, "read_state", return_value={}), \
             patch.object(runner.budget_v16, "reconciled_pilot_bill",
                          return_value=(Decimal("0.25"), Decimal("0.6554915732"))), \
             patch.object(runner, "guarded_wallet",
                          return_value=(Decimal("536.38"), "bounded_snapshot", Decimal("0"))), \
             patch.object(runner, "posted_costs", return_value=(Decimal("0"), bills)):
            result = runner.paid_preflight(client, "536.38", "2026-11-27T03:25:20Z")
        self.assertEqual(result["signal_bill_status"],
                         "pending_under_five_credit_hold")
        self.assertLessEqual(Decimal(result["stage_projection"]["projected_stage_credits"]),
                             Decimal("50"))

    def test_reward_pairs_stay_within_train_state_and_distinct_actions(self):
        rows = []
        for scenario, source_id in (("hard_cut", 1), ("bih_open", 2)):
            for draw, reward in enumerate((0.1, 0.9, 0.3)):
                rows.append({"split": "train", "schema_valid": True,
                             "first_shot_foul": False,
                             "scenario": scenario, "source": "v6",
                             "source_task_id": source_id,
                             "trajectory_id": f"{source_id}-{draw}",
                             "action": {"aim": draw}, "reward": reward,
                             "winner": draw % 2,
                             "local_continuation_divergence": True,
                             "local_continuation_winner": 1 - draw % 2})
        rows.append({**rows[0], "split": "test", "trajectory_id": "dev"})
        pairs = select_pairs(rows, max_pairs=2)
        self.assertEqual(len(pairs), 2)
        self.assertEqual({a["scenario"] for a, _ in pairs},
                         {"hard_cut", "bih_open"})
        self.assertTrue(all(a["split"] == b["split"] == "train" and
                            a["source_task_id"] == b["source_task_id"] and
                            a["action"] != b["action"] for a, b in pairs))

    def test_reward_audit_replays_each_trajectory_once_and_checks_each_occurrence(self):
        row = {"trajectory_id": "tid-1", "reward": 0.7}
        records = {"tid-1": {"native": True}}
        cache = {}
        with patch("diverse_collection_v18_train.reward_alignment.replay_native_record",
                   return_value=row) as replay:
            _checked_replay(row, records, cache)
            _checked_replay(dict(row), records, cache)
            replay.assert_called_once_with(records["tid-1"])
            with self.assertRaisesRegex(ValueError, "exact physical replay"):
                _checked_replay({**row, "reward": 0.2}, records, cache)


if __name__ == "__main__":
    unittest.main()
