"""Physical checks for the experimental dense tactical reward."""

from __future__ import annotations

import json
import unittest

from diverse_collection_v1.dataset import load_state
from diverse_collection_v2.reward import grade_response


class DenseTacticalRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open("diverse_collection_v1/selection_witnesses.json") as handle:
            cls.witnesses = json.load(handle)

    def _case(self, scenario: str):
        witness = next(row for row in self.witnesses
                       if row["split"] == "train" and row["scenario"] == scenario)
        state = next(load_state(task_id, "train") for task_id in range(36)
                     if load_state(task_id, "train")["state_sha256"] ==
                     witness["state_sha256"])
        return state, witness["shot"]

    def test_side_spin_reward_uses_physical_successor(self) -> None:
        state, shot = self._case("position")
        spun = grade_response(json.dumps(shot), state)
        center = grade_response(json.dumps({**shot, "side_spin": 0}), state)
        self.assertEqual(spun.kind, "retained_called_pot")
        self.assertEqual(center.kind, "retained_called_pot")
        self.assertTrue(spun.event["called_pot"])
        self.assertTrue(center.event["called_pot"])
        self.assertGreater(spun.metrics["own_after"], center.metrics["own_after"])
        self.assertGreater(spun.reward, center.reward)

    def test_defense_reward_uses_opponents_actual_next_table(self) -> None:
        state, shot = self._case("safety")
        result = grade_response(json.dumps(shot), state)
        self.assertEqual(result.kind, "clean_defense")
        self.assertFalse(result.event["foul"])
        self.assertGreater(result.metrics["opponent_before"],
                           result.metrics["opponent_after"])
        self.assertGreater(result.reward, .5)

    def test_incomplete_full_control_action_is_zero(self) -> None:
        state, _ = self._case("safety")
        result = grade_response('{"angle_deg":90,"power":0.5}', state)
        self.assertEqual(result.kind, "invalid_action")
        self.assertFalse(result.schema_valid)
        self.assertEqual(result.reward, 0)


if __name__ == "__main__":
    unittest.main()
