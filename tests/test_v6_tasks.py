"""Reachability, rack variation, and deterministic split checks for v6."""

import tempfile
import unittest
import io
from contextlib import redirect_stdout
from collections import Counter
from pathlib import Path

from physics_v2.engine import TABLE, validate_task
from physics_v6.rack import make_varied_break
from physics_v6.tasks import (TEST_TARGETS, TRAIN_TARGETS, game_states,
                              load_task, physical_geometry, state_fingerprint,
                              stratum, write_tasks)
from physics_v6.validate import _prior_test_positions


class V6TaskTests(unittest.TestCase):
    def test_varied_racks_are_legal_and_physically_distinct(self):
        racks = [make_varied_break(600_000_000 + i) for i in range(8)]
        for rack in racks:
            validate_task(rack)
            self.assertEqual(rack["phase"], "break")
            self.assertEqual(rack["placement"], "behind_line")
            eight = next(ball for ball in rack["balls"] if ball["id"] == "8")
            self.assertLess(abs(eight["x"] - TABLE.w / 2), .003)
            self.assertLess(abs(eight["y"] - TABLE.l * .73), .003)
        self.assertEqual(len({physical_geometry(rack) for rack in racks}), 8)

    def test_game_histories_reproduce_without_repositioning_balls(self):
        a = list(game_states(600_000_001, max_shots=8))
        b = list(game_states(600_000_001, max_shots=8))
        self.assertEqual(a, b)
        self.assertEqual(a[0]["phase"], "break")
        self.assertTrue(all(s["group"] == s["groups"][s["turn"]] for s in a))
        for state in a:
            validate_task(state)
            self.assertIn(stratum(state), TRAIN_TARGETS)

    def test_tiny_balanced_dataset_is_reproducible_and_leak_free(self):
        train_targets = {key: 2 for key in TRAIN_TARGETS}
        test_targets = {key: 2 for key in TEST_TARGETS}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            with redirect_stdout(io.StringIO()):
                one = write_tasks(path, train_targets=train_targets,
                                  test_targets=test_targets, legacy_train=False,
                                  max_episodes=100, progress_every=0)
            train = [load_task(i, "train", path) for i in range(30)]
            test = [load_task(i, "test", path) for i in range(30)]
            self.assertEqual(Counter(r["scenario"] for r in train), train_targets)
            self.assertEqual(Counter(r["scenario"] for r in test), test_targets)
            self.assertFalse({r["rack_seed"] for r in train} &
                             {r["rack_seed"] for r in test})
            self.assertFalse({state_fingerprint(r) for r in train} &
                             {state_fingerprint(r) for r in test})
            prior_labeled, prior_geometry = _prior_test_positions()
            self.assertFalse({state_fingerprint(r) for r in train + test} & prior_labeled)
            self.assertFalse({physical_geometry(r) for r in train + test} & prior_geometry)
            with redirect_stdout(io.StringIO()):
                two = write_tasks(path, train_targets=train_targets,
                                  test_targets=test_targets, legacy_train=False,
                                  max_episodes=100, progress_every=0)
            self.assertEqual(one["tasks_sha256"], two["tasks_sha256"])


if __name__ == "__main__":
    unittest.main()
