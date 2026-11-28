"""Offline pricing and exact physical-signal gates for the v4 screen."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from diverse_collection_v4.selection import selected_ids, selected_state
from diverse_collection_v4_screen import (
    DIAGNOSTICS, EVAL_OPTIONS, PHASE_CAPS, PRIOR_V3_DIAGNOSTIC_EVAL_IDS,
    SAMPLE_ROLLOUTS, baseline_v3_comparison, budget_gate,
    diagnostic_preflight_pricing, diagnostic_pricing, replay_native,
    sample_pricing, signal_summary, validate_local_spec, verify_spec,
    wallet_quote,
)
from diverse_collection_v4.spec import build_spec
from physics_v3.prompt import SYSTEM_PROMPT


def synthetic_rows(*, joint_train_ids: set[int] | None = None) -> list[dict]:
    """Make 256 identity-checked rows; only selected states have clean signal."""
    joint_train_ids = joint_train_ids or {1, 2, 4, 5, 7, 8, 10}
    rows = []
    for split in ("train", "test"):
        for source_id in selected_ids(split):
            state = selected_state(source_id, split)
            for repeat in range(8):
                joint = split == "train" and source_id in joint_train_ids
                actor_win = joint and repeat >= 4
                defense = state["scenario"] == "safety" and source_id in {1, 4}
                spin = state["scenario"] == "position" and source_id in {2, 5}
                rows.append({
                    "trajectory_id": f"traj-{split}-{source_id}-{repeat}",
                    "split": split, "state_index": source_id,
                    "state_sha256": state["state_sha256"],
                    "scenario": state["scenario"],
                    "reward": .95 if actor_win else .05,
                    "winner": state["turn"] if actor_win else 1 - state["turn"],
                    "schema_valid": True, "first_shot_foul": False,
                    "tactical_kind": "clean_defense" if defense else
                                     "retained_called_pot" if spin else "other",
                    "tactical_metrics": {"positive_drop": .03} if defense else
                                        {"positive_spin_gain": .03} if spin else {},
                    "action": {"intent": "pot",
                               "angle_deg": repeat if joint else 0,
                               "side_spin": .2 if spin else 0},
                })
    return rows


class V4ScreenGateTests(unittest.TestCase):
    def test_wallet_holds_prior_allowances_and_needs_fresh_optimizer_quote(self):
        quote = wallet_quote("542.04", "diagnostic", user_anchor=True)
        self.assertEqual(quote["uncommitted_after_all_holds_credits"], "32.7272")
        self.assertTrue(quote["passes"])
        self.assertEqual(PHASE_CAPS["diagnostic"], 9)
        self.assertEqual(PHASE_CAPS["sample"], 2)
        self.assertFalse(quote["provider_dollar_or_rollout_autostop"])
        for phase in ("diagnostic", "upload", "sample"):
            wallet, quoted = budget_gate("542.04", None, phase, user_anchor=True)
            self.assertEqual(str(wallet), "542.04")
            self.assertEqual(quoted["uncommitted_after_all_holds_credits"],
                             "32.7272")
        with self.assertRaisesRegex(RuntimeError, "cannot authorize"):
            budget_gate("542.04", None, "future_pilot_reserve", user_anchor=True)
        with self.assertRaisesRegex(RuntimeError, "match"):
            budget_gate("542.00", None, "sample", user_anchor=True)
        with self.assertRaisesRegex(RuntimeError, "invented"):
            budget_gate("542.04", "2026-11-26T20:00:00Z", "sample",
                        user_anchor=True)
        now = datetime.now(timezone.utc)
        checked = (now - timedelta(minutes=1)).isoformat()
        self.assertTrue(budget_gate("542.04", checked,
                                    "future_pilot_reserve")[1]["passes"])
        with self.assertRaisesRegex(RuntimeError, "15 minutes"):
            budget_gate("542.04", (now - timedelta(hours=1)).isoformat(),
                        "future_pilot_reserve")

    def test_balanced_256_shot_options_and_billed_price_caps(self):
        self.assertEqual(len(DIAGNOSTICS), 4)
        self.assertEqual(SAMPLE_ROLLOUTS, 256)
        self.assertEqual(EVAL_OPTIONS["val_num_tasks"], 32)
        self.assertEqual(EVAL_OPTIONS["val_trajectories_per_task"], 8)
        self.assertEqual(EVAL_OPTIONS["temperature"], 1.0)
        old_bills = {run_id: "0.0005"
                     for run_id in PRIOR_V3_DIAGNOSTIC_EVAL_IDS.values()}
        preflight = diagnostic_preflight_pricing(old_bills)
        self.assertEqual(preflight["projected_four_diagnostics_credits"],
                         "0.0160")
        self.assertTrue(preflight["passes"])
        with self.assertRaisesRegex(RuntimeError, "have not posted"):
            diagnostic_preflight_pricing({})
        rows = [{"split": split, "state_index": source_id,
                 "eval_run_id": f"evr_v4_{i}"}
                for i, (split, source_id) in enumerate(DIAGNOSTICS)]
        current_bills = {f"evr_v4_{i}": "0.0005" for i in range(4)}
        pricing = diagnostic_pricing(rows, current_bills)
        self.assertEqual(pricing["weighted_256_shot_reference_credits"],
                         "0.1280")
        self.assertEqual(pricing["projected_256_shot_credits_2x"], "0.2560")
        self.assertTrue(pricing["passes_sample_cap"])
        measured = sample_pricing(rows, {**old_bills, **current_bills})
        self.assertEqual(measured["approved_projection_credits"], "0.2560")
        self.assertEqual(measured["price_reference_multiplier"], "2")
        fallback = sample_pricing(rows, old_bills)
        self.assertEqual(fallback["approved_projection_credits"], "0.5120")
        self.assertEqual(fallback["price_reference_multiplier"], "4")
        self.assertTrue(fallback["passes_sample_cap"])
        inflated = {**old_bills, "evr_v4_0": "0.1"}
        self.assertFalse(sample_pricing(rows, inflated)["passes_sample_cap"])

    def test_cloud_task_mapping_preserves_sparse_v1_source_ids(self):
        expected = build_spec()
        tasks = [SimpleNamespace(
            split=task.split, label=task.name, task_id=f"cloud-{i}",
            runtime_id="rt-v4", build_status="ready",
            run_command=task.run_command,
            task_categories=[SimpleNamespace(label=tag) for tag in task.tags],
        ) for i, task in enumerate(expected.tasks)]
        client = SimpleNamespace(specs=SimpleNamespace(
            retrieve=lambda _: SimpleNamespace(agent_id=
                "agt_3cba480f6c9941af8108360e76ac4be5",
                name=expected.name, description=expected.description),
            retrieve_readiness=lambda _: SimpleNamespace(ready=True),
            tasks=SimpleNamespace(list=lambda *args, **kwargs: tasks),
            runtimes=SimpleNamespace(list=lambda *args, **kwargs: [
                SimpleNamespace(runtime_id="rt-v4", content_hash="hash")]),
        ))
        mapping, cloud_hash = verify_spec(client, "bm-v4")
        self.assertEqual(cloud_hash, "hash")
        self.assertEqual(mapping["cloud-0"], ("train", 1))
        self.assertEqual(mapping["cloud-1"], ("train", 2))
        self.assertEqual(mapping["cloud-2"], ("train", 4))
        self.assertEqual(mapping["cloud-24"], ("test", 1))
        tasks[2].run_command += " --wrong"
        with self.assertRaisesRegex(RuntimeError, "task differs"):
            verify_spec(client, "bm-v4")

    def test_tag_limit_fails_locally_before_a_diagnostic_claim(self):
        spec = build_spec()
        spec.tasks[0].tags.append("x" * 65)
        with patch("diverse_collection_v4_screen.build_spec", return_value=spec):
            with self.assertRaisesRegex(RuntimeError, "64-character limit"):
                validate_local_spec()

    def test_joint_clean_signal_improves_matched_v13_screen(self):
        rows = synthetic_rows()
        summary = signal_summary(rows)
        self.assertTrue(summary["passes"], summary["gates"])
        self.assertEqual(summary["train_states_with_joint_clean_signal"], 7)
        self.assertEqual(summary["joint_by_scenario"],
                         {"safety": 4, "position": 3})
        self.assertEqual(summary["distinct_clean_safety_states"],
                         {"train": 2, "test": 2})
        self.assertEqual(summary["distinct_declared_safety_states"],
                         {"train": 0, "test": 0})
        self.assertEqual(summary["distinct_useful_side_spin_states"],
                         {"train": 2, "test": 2})
        comparison = baseline_v3_comparison(summary)
        self.assertEqual(comparison["old_joint_clean_signal_states"], 6)
        self.assertTrue(comparison["new_exceeds_old_joint_count"])
        only_six = signal_summary(synthetic_rows(joint_train_ids={1, 2, 4, 5, 7, 8}))
        self.assertFalse(only_six["passes"])
        self.assertFalse(only_six["gates"]
                         ["at_least_seven_train_states_with_joint_clean_signal"])
        self.assertEqual(only_six["joint_by_scenario"],
                         {"safety": 3, "position": 3})

    def test_fouls_and_rare_actions_cannot_falsely_pass(self):
        rows = synthetic_rows()
        for row in rows:
            if (row["split"] == "train" and row["state_index"] in {1, 2, 4,
                                                                      5, 7, 8, 10}
                    and row["action"]["angle_deg"] >= 4):
                row["first_shot_foul"] = True
                row["reward"] = 0.0
        summary = signal_summary(rows)
        self.assertFalse(summary["passes"])
        self.assertEqual(summary["train_states_with_joint_clean_signal"], 0)
        no_test_skills = synthetic_rows()
        for row in no_test_skills:
            if row["split"] == "test":
                row["tactical_kind"] = "other"
        summary = signal_summary(no_test_skills)
        self.assertFalse(summary["gates"]
                         ["physical_clean_defense_in_two_train_one_test_state"])
        self.assertFalse(summary["gates"]
                         ["useful_side_spin_in_two_train_one_test_state"])
        malformed = synthetic_rows()
        for row in malformed[:13]:
            row["schema_valid"] = False
            row["action"] = None
        self.assertFalse(signal_summary(malformed)["gates"]
                         ["at_least_95_percent_schema_valid"])
        duplicated = synthetic_rows()
        duplicated[0]["trajectory_id"] = duplicated[1]["trajectory_id"]
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            signal_summary(duplicated)

    def test_replay_requires_exact_v14_prompt_and_provider_reward(self):
        state = selected_state(1, "train")
        raw = json.dumps({"intent": "safety", "angle_deg": 90,
                          "power": .5, "side_spin": 0, "top_spin": 0,
                          "elevation_deg": 0})
        grade = SimpleNamespace(
            reward=.37, schema_valid=True, kind="continued_game", winner=0,
            tactical_kind="clean_defense", tactical_metrics={"positive_drop": .1},
            summary=lambda: {"reward": .37, "kind": "continued_game",
                             "winner": 0, "schema_valid": True,
                             "tactical_kind": "clean_defense",
                             "tactical_metrics": {"positive_drop": .1}},
        )
        explanation = json.dumps({"task_id": 1, "split": "train",
                                  "repeat_index": 0,
                                  "scenario": state["scenario"],
                                  "state_sha256": state["state_sha256"],
                                  **grade.summary()})
        messages = [SimpleNamespace(role="system", content=SYSTEM_PROMPT),
                    SimpleNamespace(role="user", content="v14 exact public table"),
                    SimpleNamespace(role="assistant", content=raw)]
        item = SimpleNamespace(trajectory_id="traj-v4", reward=.37,
                               termination_reason="ENV_DONE")
        detail = SimpleNamespace(
            trajectory_id="traj-v4",
            steps=[SimpleNamespace(has_error=False, messages=messages)],
            reward_components=[SimpleNamespace(name=
                "diverse_v4_postbreak_fullgame_hybrid", value=.37,
                explanation=explanation)],
        )
        with (patch("diverse_collection_v4_screen.observation",
                    return_value="v14 exact public table"),
              patch("diverse_collection_v4_screen.grade_response",
                    return_value=grade)):
            row = replay_native(item, detail, "train", 1)
            self.assertEqual(row["state_index"], 1)
            self.assertEqual(row["reward"], .37)
            messages[1].content = "different prompt"
            with self.assertRaisesRegex(RuntimeError, "prompt"):
                replay_native(item, detail, "train", 1)
            messages[1].content = "v14 exact public table"
            detail.reward_components[0].value = .38
            with self.assertRaisesRegex(RuntimeError, "physical"):
                replay_native(item, detail, "train", 1)


if __name__ == "__main__":
    unittest.main()
