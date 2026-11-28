"""Small offline fixtures for the read-only calibration counterfactual."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import decision_v12_counterfactual as counterfactual
from decision_v10.dataset import load_pilot_state
from decision_v10.opponent import GuardedSearchOpponent


class CounterfactualTests(unittest.TestCase):
    def test_incomplete_eval_fails_before_reading_rewards(self) -> None:
        run = SimpleNamespace(status="running", total_rollouts=120)
        progress = SimpleNamespace(total_rollouts=120, remaining_rollouts=3,
                                   live=SimpleNamespace(scored_rollouts=117))
        client = SimpleNamespace(evals=SimpleNamespace(runs=SimpleNamespace(
            retrieve=lambda *_: run, progress=lambda *_: progress)))
        with self.assertRaisesRegex(RuntimeError, "incomplete or failed"):
            counterfactual.require_complete_run(client, "evr_partial")

        # A completed run can still contain a truncated, ungraded rollout.
        run.status = "completed"
        progress.remaining_rollouts = 0
        progress.live.scored_rollouts = 119
        progress.live.failed_rollouts = 1
        with self.assertRaisesRegex(RuntimeError, "incomplete or failed"):
            counterfactual.require_complete_run(client, "evr_truncated")

    def test_one_native_actor_turn_is_recovered_and_outcome_checked(self) -> None:
        state = load_pilot_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        item = SimpleNamespace(trajectory_id="traj_fixture", task_id="bmt_fixture")
        native = {"winner": 1, "schema_valid": True, "reward": 0.1}
        explanation = {"state_sha256": state["state_sha256"], "winner": 1,
                       "schema_valid": True, "reward": 0.1,
                       "first_event": {"fixture": True}}
        trajectory = SimpleNamespace(
            status="completed", termination_reason="ENV_DONE",
            task_id="bmt_fixture", num_steps=1,
            steps=[SimpleNamespace(messages=[
                SimpleNamespace(role="system", content="system"),
                SimpleNamespace(role="user", content="state"),
                SimpleNamespace(role="assistant", content=raw),
            ])],
            reward_components=[SimpleNamespace(explanation=json.dumps(explanation))],
        )
        client = SimpleNamespace(trajectories=SimpleNamespace(
            retrieve=lambda *_args, **_kwargs: trajectory))
        with patch("decision_v12_counterfactual._audit_reward", return_value=native):
            record = counterfactual.audit_sample(client, item, 0)
        self.assertTrue(record["schema_valid"])
        self.assertEqual(record["outcome"], 0.0)
        self.assertEqual(record["first_event_v11"], {"fixture": True})
        self.assertIsNotNone(record["canonical_action"])

    def test_guarded_replay_event_gate_and_reward_span_fixture(self) -> None:
        state = load_pilot_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        row = {
            "trajectory_id": "traj_valid", "task_id": "bmt_one",
            "index": 0, "scenario": state["scenario"],
            "state_sha256": state["state_sha256"],
            "raw": raw, "canonical_action": raw,
            "schema_valid": True, "outcome": 0.0,
            "first_event_v11": None, "reward_v11": 0.1,
            "reward_v12": None,
        }
        replayed = counterfactual.replay_valid_shots([row])
        self.assertEqual(len(replayed), 1)
        self.assertEqual(replayed[0]["first_event"]["player"], state["turn"])
        self.assertEqual(replayed[0]["reward_details_v12"]["kind"], "called_pot")
        with self.assertRaisesRegex(RuntimeError, "first event differs"):
            counterfactual.attach_replays([row], replayed)
        row["first_event_v11"] = replayed[0]["first_event"]
        counterfactual.attach_replays([row], replayed)
        self.assertAlmostEqual(row["reward_v12"], 0.197524, places=6)

        # Synthetic same-state rows test the span comparison independently
        # of the guarded physics fixture. Invalid shots have zero under both
        # reward formulas, so a separate all-invalid group stays tied.
        second = {**row, "trajectory_id": "traj_other_valid",
                  "canonical_action": "other legal pot", "reward_v11": 0.1,
                  "reward_v12": 0.16}
        invalid_a = {**row, "trajectory_id": "traj_invalid_a", "task_id": "bmt_two",
                     "index": 1, "raw": None, "canonical_action": None,
                     "schema_valid": False, "first_event_v11": None,
                     "reward_v11": 0.0, "reward_v12": 0.0}
        invalid_b = {**invalid_a, "trajectory_id": "traj_invalid_b"}
        report = counterfactual.summarize(
            [row, second, invalid_a, invalid_b], expected_tasks=2, repeats=2)
        self.assertEqual(report["v11_no_signal_states"], 2)
        self.assertEqual(report["v12_no_signal_states"], 1)
        self.assertEqual(report["valid_replayed_actor_shots"], 2)
        self.assertEqual(report["invalid_actor_shots_scored_zero"], 2)


if __name__ == "__main__":
    unittest.main()
