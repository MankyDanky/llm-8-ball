"""Fail-closed checks for the predeclared v5 native signal gate."""

from __future__ import annotations

import unittest

from diverse_collection_v5.selection import selected_state
from diverse_collection_v5_screen import (SAMPLE_ROLLOUTS, TASKS,
                                          _tag_identity, signal_summary)


class DiverseV5ScreenTests(unittest.TestCase):
    def test_flat_invalid_sample_never_passes_signal_gate(self):
        rows = []
        for task in TASKS:
            split, source, source_id, repeat_index = _tag_identity(task)
            state = selected_state(source, source_id, split)
            for attempt in range(4):
                rows.append({"trajectory_id": f"fake-{task.name}-{attempt}",
                             "split": split, "source": source,
                             "source_task_id": source_id,
                             "repeat_index": repeat_index,
                             "scenario": state["scenario"],
                             "state_sha256": state["state_sha256"],
                             "reward": 0.0, "winner": 1 - state["turn"],
                             "schema_valid": False, "first_shot_foul": False,
                             "tactical_kind": "invalid_action",
                             "tactical_metrics": {}, "action": None})
        self.assertEqual(len(rows), SAMPLE_ROLLOUTS)
        result = signal_summary(rows)
        self.assertEqual(result["native_rollouts"], 432)
        self.assertFalse(result["passes"])
        self.assertTrue(result["gates"]["all_432_native_env_done"])
        self.assertFalse(result["gates"]["at_least_95_percent_schema_valid"])
        self.assertFalse(result["gates"]["physical_defense_in_train_and_test_safety"])
        self.assertFalse(result["gates"]["useful_side_spin_in_train_and_test_position"])


if __name__ == "__main__":
    unittest.main()
