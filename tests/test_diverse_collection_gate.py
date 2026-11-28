"""Offline checks for strict native capture and SFT import gates."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from decision_v10.harness import game_from_state
from diverse_collection_gate import (
    PROMPT_SHA256, SOURCE_CHECKPOINT_ID, budget_arithmetic, expected_members,
    plan, replay_row, summarize,
)
from diverse_collection_v1.dataset import WITNESS_PATH, load_state
from diverse_collection_v1.reward import grade_response
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT


class CollectorNativeGateTests(unittest.TestCase):
    def test_budget_keeps_unposted_bills_and_prompt_allowance(self) -> None:
        result = budget_arithmetic(489.5671, 0, 5.9072, 60)
        self.assertAlmostEqual(result["arithmetic_headroom_after_diagnostic_usd"],
                               26.3401, places=4)
        self.assertTrue(result["passes_arithmetic"])
        self.assertFalse(result["verified_wallet_balance"])

    def test_plan_is_staged_full_control_without_witness_leak(self) -> None:
        report = plan()
        self.assertFalse(report["cloud_resource_created"])
        self.assertEqual((report["train_tasks"], report["test_tasks"]), (36, 12))
        self.assertIn("unrestricted", report["model_controls"])

    def test_native_position_capture_replays_unchanged_protocol(self) -> None:
        state = load_state(2, "train")
        witness = next(row for row in json.loads(WITNESS_PATH.read_text())
                       if row["scenario"] == "position" and
                       row["state_sha256"] == state["state_sha256"])
        raw = json.dumps(witness["shot"])
        grade = grade_response(raw, state)
        explanation = json.dumps({"task_id": 2, "split": "train",
                                  "scenario": "position",
                                  "state_sha256": state["state_sha256"],
                                  **grade.summary()})
        messages = [
            SimpleNamespace(role="system", content=SYSTEM_PROMPT),
            SimpleNamespace(role="user", content=observation(
                game_from_state(state), state["shot_index"])),
            SimpleNamespace(role="assistant", content=raw),
        ]
        detail = SimpleNamespace(
            trajectory_id="traj_native_test", task_id="bmt_native_test",
            reward=grade.reward,
            steps=[SimpleNamespace(has_error=False, messages=messages)],
            reward_components=[SimpleNamespace(name="diverse_v1_guarded_outcome",
                                               value=grade.reward,
                                               explanation=explanation)],
        )
        metadata = SimpleNamespace(
            trajectory_id="traj_native_test", task_id="bmt_native_test",
            status="completed", termination_reason="ENV_DONE",
            reward=grade.reward,
        )
        row = replay_row(metadata, detail, ("train", 2))
        self.assertTrue(row["desired_outcome"])
        self.assertTrue(row["import_eligible"])
        self.assertNotEqual(row["side_spin"], 0)
        messages[1].content += " private teacher shot"
        with self.assertRaisesRegex(RuntimeError, "prompt/reply"):
            replay_row(metadata, detail, ("train", 2))

    def test_rare_skill_screen_requires_actual_distinct_effective_outcomes(self) -> None:
        rows = []
        for scenario in ("break", "safety", "position"):
            for i in range(8):
                desired = scenario == "break" or i in {0, 2, 4}
                rows.append({"trajectory_id": f"traj_{scenario}_{i}",
                             "state_sha256": f"{scenario}_state_{i // 2}",
                             "scenario": scenario,
                             "reward": .85 if desired else .10,
                             "desired_outcome": desired,
                             "import_eligible": desired,
                             "kind": {"break": "useful_legal_break",
                                      "safety": "effective_legal_defense",
                                      "position": "effective_spin_position"}[scenario]
                                     if desired else "no_gain",
                             "schema_valid": True, "side_spin": 0.5 if
                             scenario == "position" and desired else 0,
                             "top_spin": 0, "elevation_deg": 0,
                             "intent": scenario})
        self.assertTrue(summarize(rows, source_kind="training")
                        ["passes_train_signal_screen"])
        for row in rows:
            if row["scenario"] == "position":
                row["desired_outcome"] = False
                row["kind"] = "legal_win"
        self.assertFalse(summarize(rows, source_kind="training")
                         ["passes_train_signal_screen"])

    def test_import_membership_only_threshold_eligible_native_ids(self) -> None:
        base = {"version": "diverse-collector-native-source-v1",
                "prompt_sha256": PROMPT_SHA256,
                "parent_checkpoint_id": SOURCE_CHECKPOINT_ID}
        train = {**base, "source_run_id": "trn_test", "source_kind": "training",
                 "rows": [{"trajectory_id": "traj_train", "split": "train", "reward": .84,
                           "scenario": "safety", "kind": "effective_legal_defense",
                           "state_sha256": "state_train"},
                          {"trajectory_id": "traj_low", "split": "train", "reward": .60,
                           "scenario": "safety", "kind": "ineffective_defense",
                           "state_sha256": "state_low"}]}
        heldout = {**base, "source_run_id": "evr_test", "source_kind": "eval",
                   "rows": [{"trajectory_id": "traj_heldout", "split": "test", "reward": .90,
                             "scenario": "position", "kind": "effective_spin_position",
                             "state_sha256": "state_heldout"}]}
        members = expected_members([train, heldout], .78)
        self.assertEqual(set(members), {"traj_train", "traj_heldout"})
        self.assertEqual(members["traj_train"]["split"], "train")
        self.assertEqual(members["traj_heldout"]["split"], "heldout")


if __name__ == "__main__":
    unittest.main()
