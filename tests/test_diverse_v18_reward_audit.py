"""The reward-order audit must never select held-out or foul examples."""

from __future__ import annotations

import unittest

from diverse_collection_v18_reward_audit import _read_source, select_pairs


class RewardAuditSelectionTests(unittest.TestCase):
    def test_pinned_native_selection_is_train_only_and_clean(self) -> None:
        report = _read_source()
        pairs = select_pairs(report["rows"], 24)
        self.assertEqual(len(pairs), 24)
        self.assertEqual(len({(a["source"], a["source_task_id"])
                              for a, _ in pairs}), 17)
        for a, b in pairs:
            self.assertEqual(a["split"], "train")
            self.assertEqual(b["split"], "train")
            self.assertEqual((a["source"], a["source_task_id"], a["state_sha256"]),
                             (b["source"], b["source_task_id"], b["state_sha256"]))
            self.assertTrue(a["schema_valid"] and b["schema_valid"])
            self.assertFalse(a["first_shot_foul"] or b["first_shot_foul"])
            self.assertNotEqual(a["action"], b["action"])

    def test_pair_selection_rejects_empty_budget(self) -> None:
        with self.assertRaises(ValueError):
            select_pairs([], 0)


if __name__ == "__main__":
    unittest.main()
