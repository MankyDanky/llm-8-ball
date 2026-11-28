"""Meaningful curriculum checks before any managed training spend."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from league_v4.openings import verify_openings, TRAIN_SEED_BASE, TEST_SEED_BASE
from league_v6.packaging import stage_runtime
from league_v6.spec import (TRAIN_GAMES, TEST_GAMES, build_spec,
                            opponent_for_episode)


class LeagueV6SpecTests(unittest.TestCase):
    def test_exact_mixture_and_both_seats_share_opponent(self) -> None:
        counts = Counter(opponent_for_episode(i, "train")
                         for i in range(0, TRAIN_GAMES, 2))
        self.assertEqual(counts, {"step49": 250, "step150": 125, "physics": 125})
        for index in range(0, TRAIN_GAMES, 2):
            self.assertEqual(opponent_for_episode(index, "train"),
                             opponent_for_episode(index + 1, "train"))
        self.assertEqual({opponent_for_episode(i, "test")
                          for i in range(TEST_GAMES)}, {"step49"})

    def test_task_manifest_and_split_integrity(self) -> None:
        spec = build_spec()
        self.assertEqual(len(spec.tasks), TRAIN_GAMES + TEST_GAMES)
        self.assertEqual(len({task.name for task in spec.tasks}), len(spec.tasks))
        for task in spec.tasks:
            if "--opponent frozen" in task.run_command:
                self.assertIn("POOL_MATCH_ORG_KEY", task.env_vars)
            else:
                self.assertIn("--opponent physics", task.run_command)
                self.assertNotIn("POOL_MATCH_ORG_KEY", task.env_vars)
        openings = verify_openings()
        self.assertTrue({TRAIN_SEED_BASE + i for i in range(TRAIN_GAMES // 2)}
                        <= set(openings))
        self.assertTrue({TEST_SEED_BASE + i for i in range(TEST_GAMES // 2)}
                        <= set(openings))
        self.assertFalse({TRAIN_SEED_BASE + i for i in range(TRAIN_GAMES // 2)} &
                         {TEST_SEED_BASE + i for i in range(TEST_GAMES // 2)})

    def test_runtime_contains_entrypoint_and_shared_game_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            for name in ("Dockerfile", "league_v6/harness.py",
                         "league_v4/harness.py", "league_v4/openings.jsonl",
                         "physics_v3/prompt.py", "play/server.py"):
                self.assertTrue((Path(root) / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
