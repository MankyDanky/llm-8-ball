"""Offline wallet arithmetic and model-signal gates for the v3 launcher."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from diverse_collection_v1.dataset import load_state
from diverse_collection_v3_pilot import (DIAGNOSTICS, MODEL, PILOT_STEPS,
                                         PRIOR_DIAGNOSTIC_EVAL_IDS,
                                         SAMPLE_ROLLOUTS, TRAIN_OPTIONS,
                                         budget_gate, diagnostic_audit, diagnostic_pricing,
                                         fresh_wallet,
                                         pilot_projection, sample_pricing,
                                         signal_summary, wallet_quote)


class V3PilotGateTests(unittest.TestCase):
    def test_wallet_uses_balance_and_only_future_holds(self) -> None:
        quote = wallet_quote("542.04", "diagnostic")
        self.assertEqual(quote["uncommitted_after_all_holds_credits"], "46.9472")
        self.assertTrue(quote["passes"])
        self.assertFalse(quote["posted_ledger_subtracted_again"])
        self.assertFalse(quote["provider_dollar_or_rollout_autostop"])
        self.assertEqual(wallet_quote("542.04", "sample")
                         ["uncommitted_after_all_holds_credits"], "58.9472")
        self.assertEqual(wallet_quote("542.04", "upload")
                         ["uncommitted_after_all_holds_credits"], "55.9472")
        self.assertEqual(wallet_quote("542.04", "pilot")
                         ["uncommitted_after_all_holds_credits"], "60.9472")
        self.assertFalse(wallet_quote("490", "diagnostic")["passes"])

    def test_paid_commands_require_recent_explicit_wallet_quote(self) -> None:
        now = datetime(2026, 11, 26, 20, 0, tzinfo=timezone.utc)
        checked = now - timedelta(minutes=14)
        self.assertEqual(str(fresh_wallet("542.04", checked.isoformat(), now=now)),
                         "542.04")
        with self.assertRaisesRegex(RuntimeError, "15 minutes"):
            fresh_wallet("542.04", (now - timedelta(minutes=16)).isoformat(),
                         now=now)
        with self.assertRaisesRegex(RuntimeError, "timezone"):
            fresh_wallet("542.04", "2026-11-26T19:55:00", now=now)
        for bad in ("NaN", "Infinity", "-1"):
            with self.assertRaises(ValueError):
                wallet_quote(bad, "diagnostic")

    def test_user_reported_anchor_only_covers_low_cost_revalidation(self) -> None:
        wallet, quote = budget_gate("542.04", None, "diagnostic",
                                    user_anchor=True)
        self.assertEqual(str(wallet), "542.04")
        self.assertTrue(quote["passes"])
        self.assertIn("not a current balance", quote["wallet_source"])
        sample_quote = budget_gate("542.04", None, "sample",
                                   user_anchor=True)[1]
        self.assertTrue(sample_quote["passes"])
        self.assertEqual(sample_quote["uncommitted_after_all_holds_credits"],
                         "46.9472")
        self.assertEqual(sample_quote["prior_phase_allowances_since_anchor_credits"],
                         {"diagnostic": "9", "upload": "3"})
        with self.assertRaisesRegex(RuntimeError, "limited"):
            budget_gate("542.04", None, "pilot", user_anchor=True)
        with self.assertRaisesRegex(RuntimeError, "match"):
            budget_gate("541", None, "upload", user_anchor=True)
        with self.assertRaisesRegex(RuntimeError, "invented"):
            budget_gate("542.04", "2026-11-26T22:00:00Z", "upload",
                        user_anchor=True)

    def test_measured_pilot_cost_gate_and_finite_training(self) -> None:
        self.assertEqual(len(DIAGNOSTICS), 6)
        self.assertEqual(SAMPLE_ROLLOUTS, 384)
        self.assertEqual(TRAIN_OPTIONS["num_steps"], PILOT_STEPS)
        self.assertEqual(TRAIN_OPTIONS["max_concurrent_trajectories"], 8)
        rows = [{"split": split, "state_index": index,
                 "eval_run_id": f"evr_diag_{i}"}
                for i, (split, index) in enumerate(DIAGNOSTICS)]
        by_run = {f"evr_diag_{i}": value for i, value in
                  enumerate(("0.004", "0.005", "0.006",
                             "0.001", "0.002", "0.003"))}
        with self.assertRaisesRegex(RuntimeError, "have not posted"):
            diagnostic_pricing(rows, {k: v for k, v in by_run.items()
                                      if k != "evr_diag_5"})
        with self.assertRaisesRegex(RuntimeError, "positive"):
            diagnostic_pricing(rows, {**by_run, "evr_diag_5": "0"})
        pricing = diagnostic_pricing(rows, by_run)
        self.assertEqual(pricing["projected_384_shot_credits_2x"], "3.264")
        self.assertEqual(pricing["posted_diagnostic_total_credits"], "0.021")
        self.assertFalse(pricing["passes_sample_cap"])
        affordable_pricing = diagnostic_pricing(
            rows, {key: str(float(value) / 10) for key, value in by_run.items()})
        self.assertTrue(affordable_pricing["passes_sample_cap"])
        affordable = pilot_projection(affordable_pricing, "15.36")
        self.assertTrue(affordable["passes"])
        self.assertEqual(affordable["estimated_pilot_credits"], "46.360")
        self.assertFalse(pilot_projection(affordable_pricing, "30.72")["passes"])
        with self.assertRaises(RuntimeError):
            pilot_projection(affordable_pricing, "0")

    def test_sample_price_fallback_is_capped_and_keeps_pilot_gate_separate(self) -> None:
        rows = [{"split": split, "state_index": index,
                 "eval_run_id": f"evr_corrected_{i}"}
                for i, (split, index) in enumerate(DIAGNOSTICS)]
        old_bills = {run_id: "0.0005" for run_id in PRIOR_DIAGNOSTIC_EVAL_IDS}
        fallback = sample_pricing(rows, old_bills)
        self.assertEqual(fallback["approved_projection_credits"], "0.7680")
        self.assertEqual(fallback["price_reference_multiplier"], "4")
        self.assertTrue(fallback["passes_sample_cap"])
        partial = {**old_bills, "evr_corrected_0": "0.004"}
        self.assertFalse(sample_pricing(rows, partial)["passes_sample_cap"])
        current = {**old_bills,
                   **{f"evr_corrected_{i}": "0.0005" for i in range(6)}}
        measured = sample_pricing(rows, current)
        self.assertEqual(measured["price_reference_multiplier"], "2")
        self.assertEqual(measured["approved_projection_credits"], "0.3840")
        self.assertEqual(measured["current_diagnostic_bills_pending"], [])

    def test_diagnostic_report_binds_native_sample_to_its_eval_bill(self) -> None:
        item = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                               trajectory_id="traj_diag", reward=.5, failure=None)
        report = SimpleNamespace(benchmark_diagnostic_id="bmd_diag",
                                 status="completed", eval_run_id="evr_diag",
                                 failure=None, base_model_slug=MODEL, tasks=[item])
        client = SimpleNamespace(
            diagnostics=SimpleNamespace(
                get_status=lambda _: SimpleNamespace(status="completed"),
                get_diagnostics=lambda _: report),
            trajectories=SimpleNamespace(retrieve=lambda *args, **kwargs: object()))
        with patch("diverse_collection_v3_pilot.replay_native",
                   return_value={"trajectory_id": "traj_diag"}) as replay:
            row = diagnostic_audit(client, "bmd_diag", "train", 0)
        self.assertEqual(row["diagnostic_id"], "bmd_diag")
        self.assertEqual(row["eval_run_id"], "evr_diag")
        replay.assert_called_once()
        report.eval_run_id = ""
        with self.assertRaisesRegex(RuntimeError, "one base-Qwen"):
            diagnostic_audit(client, "bmd_diag", "train", 0)

    def test_training_requires_outcome_spread_and_rare_effective_actions(self) -> None:
        rows = []
        for split, count in (("train", 36), ("test", 12)):
            for index in range(count):
                state = load_state(index, split)
                scenario = state["scenario"]
                for repeat in range(8):
                    varied = split == "train" and index < 9
                    actor_win = varied and repeat >= 4
                    safety = scenario == "safety" and index in {1, 4}
                    spin = scenario == "position" and index in {2, 5}
                    rows.append({
                        "trajectory_id": f"traj-{split}-{index}-{repeat}",
                        "split": split, "state_index": index,
                        "state_sha256": state["state_sha256"],
                        "scenario": scenario,
                        "reward": .95 if actor_win else .05,
                        "winner": state["turn"] if actor_win else 1 - state["turn"],
                        "schema_valid": True,
                        "tactical_kind": "clean_defense" if safety else
                                         "retained_called_pot" if spin else "other",
                        "tactical_metrics": {"positive_drop": .03} if safety else
                                            {"positive_spin_gain": .03} if spin else {},
                        "action": {"intent": "pot",
                                   "angle_deg": repeat,
                                   "side_spin": .2 if spin else 0},
                    })
        summary = signal_summary(rows)
        self.assertEqual(summary["native_rollouts"], 384)
        self.assertEqual(summary["train_states_with_terminal_outcome_variation"], 9)
        self.assertEqual(summary["outcome_varied_by_scenario"],
                         {"break": 3, "safety": 3, "position": 3})
        self.assertEqual(summary["distinct_declared_safety_states"],
                         {"train": 0, "test": 0})
        self.assertEqual(summary["distinct_clean_safety_states"],
                         {"train": 2, "test": 2})
        self.assertTrue(summary["passes"])
        foul_only = [dict(row) for row in rows]
        for row in foul_only:
            if row["split"] == "train" and row["state_index"] < 9 and \
                    row["action"]["angle_deg"] < 4:
                row["first_shot_foul"] = True
                row["reward"] = 0
        foul_summary = signal_summary(foul_only)
        self.assertFalse(foul_summary["passes"])
        self.assertEqual(foul_summary["train_states_with_terminal_outcome_variation"], 0)
        self.assertFalse(foul_summary["gates"]
                         ["at_least_25_percent_train_states_clean_terminal_outcome_varied"])
        for row in rows:
            if row["split"] == "test":
                row["tactical_kind"] = "other"
        train_only_skills = signal_summary(rows)
        self.assertFalse(train_only_skills["passes"])
        self.assertFalse(train_only_skills["gates"]
                         ["physical_clean_defense_in_two_train_one_test_state"])
        self.assertFalse(train_only_skills["gates"]
                         ["useful_side_spin_in_two_train_one_test_state"])
        for row in rows:
            if row["split"] == "test":
                row["tactical_kind"] = (
                    "clean_defense" if row["scenario"] == "safety" and
                                       row["state_index"] in {1, 4} else
                    "retained_called_pot" if row["scenario"] == "position" and
                                             row["state_index"] in {2, 5} else
                    "other")
        for row in rows:
            if row["scenario"] != "break":
                state = load_state(row["state_index"], row["split"])
                row["winner"] = 1 - state["turn"]
        break_only = signal_summary(rows)
        self.assertFalse(break_only["passes"])
        self.assertFalse(break_only["gates"]
                         ["at_least_three_clean_outcome_varied_per_scenario"])
        for row in rows:
            state = load_state(row["state_index"], row["split"])
            row["winner"] = 1 - state["turn"]
        self.assertFalse(signal_summary(rows)["passes"])
        self.assertFalse(signal_summary(rows)["gates"]
                         ["at_least_25_percent_train_states_clean_terminal_outcome_varied"])


if __name__ == "__main__":
    unittest.main()
