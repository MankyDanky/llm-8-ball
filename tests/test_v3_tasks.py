"""Reachability and split checks for the v3 pool state generator."""

import tempfile
import unittest
from pathlib import Path

from physics_v2.engine import validate_task
from physics_v3.tasks import STATES_PER_RACK, load_task, make_task, write_tasks


class ReachableTaskTests(unittest.TestCase):
    def test_reproducible_valid_game_states(self):
        for index in (0, 1, 2, STATES_PER_RACK - 1):
            a = make_task(index, "train")
            b = make_task(index, "train")
            self.assertEqual(a, b)
            validate_task(a)
            self.assertEqual(a["group"], a["groups"][a["turn"]])
            self.assertEqual(a["phase"] == "break", a["placement"] == "behind_line")

    def test_splits_use_disjoint_rack_seeds(self):
        train = {make_task(i, "train")["rack_seed"] for i in range(2 * STATES_PER_RACK)}
        test = {make_task(i, "test")["rack_seed"] for i in range(2 * STATES_PER_RACK)}
        self.assertFalse(train & test)
        self.assertTrue(all(seed % 2 == 0 for seed in train))
        self.assertTrue(all(seed % 2 == 1 for seed in test))
        self.assertEqual(make_task(0, "train")["phase"], "break")
        self.assertEqual(make_task(0, "test")["phase"], "break")

    def test_materialized_tasks_load_by_split_and_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            write_tasks(path, train_count=2, test_count=2)
            self.assertEqual(load_task(1, "train", path), make_task(1, "train"))
            self.assertEqual(load_task(1, "test", path), make_task(1, "test"))
            with self.assertRaises(KeyError):
                load_task(2, "test", path)


if __name__ == "__main__":
    unittest.main()
