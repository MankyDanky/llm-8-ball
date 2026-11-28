"""Offline contract checks for the independent GPT/Claude comparison."""

from __future__ import annotations

import unittest
import hashlib
import json
import tempfile
from decimal import Decimal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hybrid_external_match_v15_run as launcher
from hybrid_external_match_v15 import harness
from hybrid_external_match_v15.openings import (
    audit_prior_openings, identities, verify_openings,
)
from hybrid_external_match_v15.report import compare_arms
from hybrid_external_match_v15.spec import MODELS, OPTIONS, build_spec
from league_v4.harness import observation as v4_observation
from prompt_v14 import observation as v14_observation


class ExternalMatchLauncherTests(unittest.TestCase):
    def test_predeclared_tables_runtime_and_31_credit_hold(self):
        self.assertEqual(len(verify_openings()), 12)
        self.assertGreater(audit_prior_openings(), 1000)
        self.assertEqual(len(identities()), 24)
        self.assertEqual(len(set(identities())), 24)
        candidate = launcher.candidate_identity("pilot", None, None, None)
        plan = launcher.plan(candidate)
        self.assertEqual(plan["runtime_sha256"], launcher.EXPECTED_RUNTIME)
        self.assertEqual(plan["full_games_total"], 96)
        self.assertEqual(plan["caps_credits"]["total"], "31")
        self.assertEqual(plan["exact_live_protocol_game_gate_hold_credits"],
                         "66")
        self.assertEqual(plan["separate_v5_screen_allowance_credits"], "2")
        self.assertEqual(plan["seeded_v5_mini_screen_hold_credits"], "2")
        self.assertLess(Decimal(plan["historical_3x_four_eval_projection_credits"]),
                        launcher.EVAL_CAP)
        self.assertTrue(plan["no_cloud_resource_created"])
        self.assertFalse(plan["provider_dollar_autostop"])

    def test_specs_share_exact_cases_prompt_controls_and_options(self):
        base = build_spec("step49", "dpy-old", "cpt-old")
        new = build_spec("candidate", "dpy-new", "cpt-new")
        self.assertEqual([task.name for task in base.tasks],
                         [task.name for task in new.tasks])
        self.assertEqual([task.run_command for task in base.tasks],
                         [task.run_command for task in new.tasks])
        self.assertEqual({task.split for task in base.tasks}, {"test"})
        self.assertTrue(all(task.env_vars[harness.DEPLOYMENT_ENV] == "dpy-old"
                            for task in base.tasks))
        self.assertTrue(all(task.env_vars[harness.CHECKPOINT_ENV] == "cpt-new"
                            for task in new.tasks))
        self.assertEqual(OPTIONS["max_output_tokens_per_turn"], 1024)
        self.assertEqual(set(MODELS), {"claude", "gpt"})

    def test_both_policies_receive_exact_v14_observation(self):
        game = harness.make_game("post", 3_750_000_000)
        expected = v14_observation(game, 0)
        observed = []

        def fake_episode(_seat, _split, actor, fixed, *, max_shots, game):
            task = game.task()
            old = v4_observation(game, 0)
            actor(task, old)
            fixed(task, old)
            return SimpleNamespace(summary=lambda: {"outcome": 0.5,
                                                     "termination_reason": "ENV_DONE"},
                                   outcome=0.5, termination_reason="ENV_DONE")

        def policy(_task, prompt):
            observed.append(prompt)
            return '{}'

        with (patch.object(harness, "guarded"),
              patch.object(harness, "play_episode", side_effect=fake_episode)):
            _result, summary = harness.play_game("post", 3_750_000_000, 0,
                                                 policy, policy)
        self.assertEqual(observed, [expected, expected])
        self.assertEqual(summary["actor_prompt_sha256"],
                         summary["fixed_prompt_sha256"])
        self.assertEqual(game.shot_spec, "v3")

    def test_paired_delta_uses_same_opening_and_seat(self):
        rows = [{"kind": kind, "seed": seed, "actor_seat": seat,
                 "outcome": 1.0} for kind, seed, seat in identities()]
        base = {"arm": "step49", "checkpoint_id": "cpt-old",
                "model": MODELS["claude"], "runtime_content_hash": "same",
                "qwen_score": 0.0, "rows": rows}
        new = {"arm": "candidate", "checkpoint_id": "cpt-new",
               "model": MODELS["claude"], "runtime_content_hash": "same",
               "qwen_score": 1.0,
               "rows": [{**row, "outcome": 0.0} for row in rows]}
        result = compare_arms(base, new, samples=1000)
        self.assertEqual(result["candidate_minus_step49_qwen_score"], 1.0)
        self.assertEqual(result["paired_rack_bootstrap_95_interval"], [1.0, 1.0])
        self.assertEqual(result["wins_by_rack"], 12)
        new["rows"] = new["rows"][:-1]
        with self.assertRaisesRegex(RuntimeError, "paired cases"):
            compare_arms(base, new, samples=1000)

    def test_pricing_fails_closed_if_diagnostics_raise_projection(self):
        bills = {run_id: value for model, run_id in
                 launcher.HISTORICAL_MINIMAL_RUNS.items()
                 for value in [launcher.HISTORICAL_MINIMAL_100[model]]}
        cost = launcher.pricing(Mock(), {}, bills)
        self.assertLess(Decimal(cost["projected_four_evaluations_credits"]),
                        launcher.EVAL_CAP)
        self.assertEqual(cost["direct_hold_credits"], "31")
        saved = {"diagnostics": {"candidate": {"claude": {
            "0": {"eval_run_id": "evr-expensive"}}}}}
        bills["evr-expensive"] = Decimal("1")
        with self.assertRaisesRegex(RuntimeError, "exceed"):
            launcher.pricing(Mock(), saved, bills)
        saved = {"evals": {"candidate": {"gpt": "evr-over-cap"}}}
        bills["evr-over-cap"] = Decimal("22")
        with self.assertRaisesRegex(RuntimeError, "exceed"):
            launcher.pricing(Mock(), saved, bills)

    def test_candidate_and_idempotency_identity(self):
        pilot = launcher.candidate_identity("pilot", None, "dpy-a", None)
        self.assertEqual(pilot["candidate_checkpoint_id"],
                         launcher.PILOT_STEP10_CHECKPOINT_ID)
        with self.assertRaisesRegex(RuntimeError, "selected step-10"):
            launcher.candidate_identity("pilot", "cpt-wrong", "dpy-a", None)
        with self.assertRaisesRegex(RuntimeError, "explicit checkpoint"):
            launcher.candidate_identity("v5", None, None, None)
        v4 = launcher.candidate_identity("v4", "cpt-v4-20", "dpy-v4", None)
        self.assertEqual(v4["candidate_training_run_id"],
                         launcher.V4_CONTINUATION_ID)
        self.assertEqual(v4["candidate_checkpoint_id"], "cpt-v4-20")
        with self.assertRaisesRegex(RuntimeError, "pinned training run"):
            launcher.candidate_identity("v4", "cpt-v4-20", "dpy-v4",
                                        "trn-unrelated")
        identity = {"candidate": "cpt-a", "runtime": "hash"}
        self.assertEqual(launcher.key("upload", identity),
                         launcher.key("upload", identity))
        self.assertNotEqual(launcher.key("upload", identity),
                            launcher.key("eval", identity))
        with patch.object(launcher, "local_runtime", return_value="hash"):
            launcher.pin_state({}, pilot)
            with self.assertRaisesRegex(RuntimeError, "another candidate_deployment_id"):
                launcher.pin_state({"candidate_deployment_id": "dpy-other"}, pilot)

    def test_v4_candidate_requires_completed_continuation_lineage_and_validation(self):
        candidate = launcher.candidate_identity("v4", "cpt-v4-20", "dpy-v4", None)
        run = SimpleNamespace(
            training_run_id=launcher.V4_CONTINUATION_ID,
            agent_id=launcher.PROJECT_ID, base_model_slug=launcher.MODEL,
            status="succeeded", parent_checkpoint_id=launcher.V4_PARENT_CHECKPOINT_ID)
        progress = SimpleNamespace(completed_steps=20, total_steps=20)
        checkpoint = SimpleNamespace(
            checkpoint_id="cpt-v4-20",
            training_run_id=launcher.V4_CONTINUATION_ID,
            base_model_slug=launcher.MODEL, is_deployable=True, step_index=20)
        deployment = SimpleNamespace(
            status="DEPLOYED", deployment_id="dpy-v4",
            agent_id=launcher.PROJECT_ID, checkpoint_id="cpt-v4-20",
            base_model_slug=launcher.MODEL, role="test",
            test_model_slug="qwen-v4-test")
        heldout = [SimpleNamespace(
            step=step, round_completed=True,
            expected_samples=launcher.V4_HELDOUT_STATES,
            completed_samples=launcher.V4_HELDOUT_STATES,
            failed_samples=0, cancelled_samples=0) for step in (0, 10, 20)]
        client = Mock()
        client.rl.runs.retrieve.return_value = run
        client.rl.runs.progress.return_value = progress
        client.rl.checkpoints.list.return_value = [checkpoint]
        client.rl.checkpoints.retrieve.return_value = checkpoint
        client.rl.rewards.list_held_out_rewards.return_value = heldout
        client.deployments.retrieve.return_value = deployment
        with (patch.object(launcher, "verify_step49"),
              patch.object(launcher, "verify_continuation_run") as verify_run):
            self.assertEqual(launcher.verify_candidate(client, candidate), 20)
            verify_run.assert_called_once()
            checkpoint.step_index = 10
            self.assertEqual(launcher.verify_candidate(client, candidate), 10)
            checkpoint.step_index = 20
            run.parent_checkpoint_id = "cpt-unrelated"
            with self.assertRaisesRegex(RuntimeError, "pilot-step-10 continuation"):
                launcher.verify_candidate(client, candidate)
            run.parent_checkpoint_id = launcher.V4_PARENT_CHECKPOINT_ID
            heldout[2].failed_samples = 1
            with self.assertRaisesRegex(RuntimeError, "held-out validation"):
                launcher.verify_candidate(client, candidate)

    def test_v4_paid_gate_requires_same_candidate_billed_physical_replay(self):
        report = {
            "run_id": "evr-v4", "bench_id": "bm-v4",
            "candidate_checkpoint_id": "cpt-v4-20",
            "runtime_content_hash": "cloud-hash",
            "native_env_done": 200, "failed_rollouts": 0,
            "rows": [{} for _ in range(200)],
            "promotion": {"predeclared_checkpoint_promotion_gate":
                          {"passed": True}},
        }
        state = {
            "organization": launcher.ORG, "project_id": launcher.PROJECT_ID,
            "model": launcher.MODEL,
            "training_run_id": launcher.V4_CONTINUATION_ID,
            "candidate_training_id": launcher.V4_CONTINUATION_ID,
            "candidate_step": launcher.V4_CONTINUATION_STEPS,
            "candidate_checkpoint_id": "cpt-v4-20",
            "specs": {"confirm": {"bench_id": "bm-v4",
                                   "cloud_runtime_content_hash": "cloud-hash"}},
            "evals": {"confirm": {"eval_id": "evr-v4",
                                  "checkpoint_id": "cpt-v4-20"}},
            "reports": {"confirm": {"eval_id": "evr-v4",
                                    "checkpoint_id": "cpt-v4-20"}},
        }
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "state.json"
            report_path = Path(folder) / "report.json"
            raw = json.dumps(report).encode()
            report_path.write_bytes(raw)
            state["reports"]["confirm"]["sha256"] = hashlib.sha256(raw).hexdigest()
            state_path.write_text(json.dumps(state))
            with (patch.object(launcher, "V4_GATE_STATE", state_path),
                  patch.object(launcher, "V4_GATE_REPORT", report_path),
                  patch.object(launcher, "v4_promotion_summary",
                               return_value=report["promotion"]),
                  patch.object(launcher, "read_v4_game_gate",
                               return_value=report) as replay):
                with self.assertRaisesRegex(RuntimeError, "unbilled"):
                    launcher.require_completed_v4_game_gate(
                        Mock(), {}, "cpt-v4-20", 20)
                self.assertEqual(launcher.require_completed_v4_game_gate(
                    Mock(), {"evr-v4": Decimal("0.2")}, "cpt-v4-20", 20),
                    "evr-v4")
                replay.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, "exact checkpoint"):
                    launcher.require_completed_v4_game_gate(
                        Mock(), {"evr-v4": Decimal("0.2")}, "cpt-other", 20)
                with self.assertRaisesRegex(RuntimeError, "exact checkpoint"):
                    launcher.require_completed_v4_game_gate(
                        Mock(), {"evr-v4": Decimal("0.2")}, "cpt-v4-20", 10)
                state["candidate_step"] = 10
                state_path.write_text(json.dumps(state))
                self.assertEqual(launcher.require_completed_v4_game_gate(
                    Mock(), {"evr-v4": Decimal("0.2")}, "cpt-v4-20", 10),
                    "evr-v4")
                state["candidate_step"] = 20
                state_path.write_text(json.dumps(state))
                report["promotion"]["predeclared_checkpoint_promotion_gate"]\
                    ["passed"] = False
                with self.assertRaisesRegex(RuntimeError, "did not pass"):
                    launcher.require_completed_v4_game_gate(
                        Mock(), {"evr-v4": Decimal("0.2")}, "cpt-v4-20", 20)

    def test_pilot_external_comparison_requires_v14_promotion_pass(self):
        report = {"promotion": {"predeclared_checkpoint_promotion_gate":
                                 {"passed": False}}, "rows": []}
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "state.json"
            report_path = Path(folder) / "report.json"
            raw = json.dumps(report).encode()
            report_path.write_bytes(raw)
            state_path.write_text(json.dumps({"reports": {"confirm": {
                "sha256": hashlib.sha256(raw).hexdigest()}}}))
            with (patch.object(launcher, "GATE_STATE", state_path),
                  patch.dict(launcher.GATE_REPORT, {"confirm": report_path}),
                  patch.object(launcher, "promotion_summary",
                               return_value=report["promotion"])):
                with self.assertRaisesRegex(RuntimeError,
                                            "did not pass its predeclared"):
                    launcher.require_completed_v14(Mock(), {})

    def test_budget_preserves_margin_and_unsettled_gate_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            v14_path = Path(folder) / "v14.json"
            v16_path = Path(folder) / "v16.json"
            v14 = {
                "candidate_checkpoint_id": "cpt-pilot",
                "diagnostics": {"post": {"diagnostic_id": "bmd-pilot"}},
                "specs": {"dev": {"bench_id": "bm-dev"},
                          "confirm": {"bench_id": "bm-confirm"}},
                "evals": {"dev": {"eval_id": "evr-pilot-dev",
                                  "checkpoint_id": "cpt-pilot"},
                          "confirm": {"eval_id": "evr-pilot-confirm",
                                      "checkpoint_id": "cpt-pilot"}},
                "reports": {"confirm": {"sha256": "report-hash"}},
            }
            v16 = {
                "candidate_checkpoint_id": "cpt-v4",
                "specs": {"dev": {"bench_id": "bm-v4-dev"},
                          "confirm": {"bench_id": "bm-v4-confirm"}},
                "evals": {"dev": {"eval_id": "evr-v4-dev",
                                  "checkpoint_id": "cpt-v4"},
                          "confirm": {"eval_id": "evr-v4-confirm",
                                      "checkpoint_id": "cpt-v4"}},
            }
            v14_path.write_text(json.dumps(v14))
            v16_path.write_text(json.dumps(v16))
            bills = {"evr-pilot-dev": Decimal("1"),
                     "evr-pilot-confirm": Decimal("20"),
                     "evr-v4-dev": Decimal("1"),
                     "evr-v4-confirm": Decimal("10")}
            direct = {"posted_full_evaluations_credits": "0.5",
                      "posted_diagnostics_credits": "0.1"}
            with (patch.object(launcher, "GATE_STATE", v14_path),
                  patch.object(launcher, "V4_GATE_STATE", v16_path)):
                held = launcher.protected_holds(bills, direct)
                self.assertEqual(held["v14_gate_remaining_credits"], "48")
                self.assertEqual(held["v16_gate_remaining_credits"], "55")
                self.assertEqual(held["external_match_remaining_credits"], "30.4")
                self.assertEqual(held["v5_screen_allowance_credits"], "2")
                self.assertEqual(held["seeded_v5_mini_screen_hold_credits"], "2")
                self.assertEqual(held["total_forward_holds_credits"],
                                 "612.7128")
                self.assertEqual(
                    held["exact_live_protocol_game_gate_hold_credits"], "66")
                self.assertTrue(held["protected_150_credit_margin_included"])
                self.assertFalse(held["posted_ledger_subtracted_from_wallet_again"])

                now = datetime.now(timezone.utc)
                ids = {"dev": "evr-pilot-dev", "confirm": "evr-pilot-confirm",
                       "diagnostic-post": "bmd-pilot"}
                observed = {name: str(bills.get(resource_id, 0))
                            for name, resource_id in ids.items()}
                bills[launcher.PILOT_ID] = Decimal("0.66")
                base = {"pilot_training_run_id": launcher.PILOT_ID,
                        "pilot_training_posted_bill_credits": "0.66",
                        "first_gate_confirm_eval_id": "evr-pilot-confirm",
                        "first_gate_report_sha256": "report-hash",
                        "billed_resource_ids": ids,
                        "posted_bills_credits": observed,
                        "first_gate_posted_bill_credits": "21",
                        "first_gate_bill_already_net_of_fresh_wallet": True,
                        "first_gate_unposted_tail_reserve_credits": "1"}
                v16["pilot_bill_observations"] = [
                    base | {"at": (now - timedelta(minutes=31)).isoformat()},
                    base | {"at": now.isoformat()}]
                v16_path.write_text(json.dumps(v16))
                reconciled = launcher.protected_holds(bills, direct)
                self.assertTrue(reconciled["v14_stable_bill_tail_released"])
                self.assertEqual(reconciled["v14_gate_remaining_credits"], "1")
                self.assertTrue(reconciled["pilot_training_hold_released"])
                self.assertEqual(reconciled["pilot_training_tail_reserve_credits"],
                                 "1")
                self.assertEqual(reconciled["total_forward_holds_credits"],
                                 "496.7128")
                self.assertEqual(launcher.require_reconciled_wallet(
                    Decimal("520.38"), now.isoformat(), reconciled),
                    Decimal("520.38"))
                with self.assertRaisesRegex(RuntimeError, "predates"):
                    launcher.require_reconciled_wallet(
                        Decimal("520.38"),
                        (now - timedelta(minutes=1)).isoformat(), reconciled)
                with self.assertRaisesRegex(RuntimeError, "has not reflected"):
                    launcher.require_reconciled_wallet(
                        Decimal("542.04"), now.isoformat(), reconciled)
                changed = dict(bills) | {"evr-pilot-confirm": Decimal("21")}
                unsettled = launcher.protected_holds(changed, direct)
                self.assertFalse(unsettled["v14_stable_bill_tail_released"])
                self.assertEqual(unsettled["v14_gate_remaining_credits"], "47")
                self.assertFalse(unsettled["pilot_training_hold_released"])
                changed_pilot = dict(bills) | {launcher.PILOT_ID: Decimal("0.67")}
                self.assertFalse(launcher.protected_holds(changed_pilot, direct)
                                 ["pilot_training_hold_released"])
                v16_path.unlink()
                planned = launcher.protected_holds(bills, direct)
                self.assertEqual(planned["v16_gate_remaining_credits"], "66")
                self.assertEqual(planned["v5_screen_allowance_credits"], "2")
                self.assertEqual(planned["seeded_v5_mini_screen_hold_credits"], "2")

    def test_v5_paid_comparison_fails_closed_without_own_game_gate(self):
        candidate = launcher.candidate_identity(
            "v5", "cpt-v5", "dpy-v5", "trn-v5")
        with self.assertRaisesRegex(RuntimeError, "V5 paid external comparison"):
            launcher.preflight(Mock(), {}, candidate, "600",
                               datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    unittest.main()
