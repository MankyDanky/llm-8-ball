"""Local manifest and staged-runtime checks for the versioned physics fix."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from league_v6.spec import opponent_for_episode as v6_opponent
from league_v8.packaging import FROZEN, stage_runtime
from league_v8.spec import (TEST_GAMES, TRAIN_GAMES, SPEC_NAME, build_spec,
                            opponent_for_episode)


class LeagueV8SpecTests(unittest.TestCase):
    def test_same_openings_seats_and_opponents_as_v6(self) -> None:
        for split, count in (("train", TRAIN_GAMES), ("test", TEST_GAMES)):
            self.assertEqual(
                [opponent_for_episode(i, split) for i in range(count)],
                [v6_opponent(i, split) for i in range(count)],
            )
        assignments = Counter(opponent_for_episode(i, "train")
                              for i in range(0, TRAIN_GAMES, 2))
        self.assertEqual(assignments,
                         {"step49": 250, "step150": 125, "physics": 125})

    def test_manifest_has_unique_tasks_and_guarded_runtime(self) -> None:
        spec = build_spec()
        self.assertEqual(spec.name, SPEC_NAME)
        self.assertEqual(len(spec.tasks), TRAIN_GAMES + TEST_GAMES)
        self.assertEqual(len({task.name for task in spec.tasks}), len(spec.tasks))
        for task in spec.tasks:
            self.assertIn("league_v8.harness", task.run_command)
            self.assertIn("league-v8", task.tags)
            if "--opponent frozen" in task.run_command:
                self.assertIn("POOL_MATCH_ORG_KEY", task.env_vars)
            else:
                self.assertIn("--opponent physics", task.run_command)
                self.assertNotIn("POOL_MATCH_ORG_KEY", task.env_vars)

        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            for name in (
                "Dockerfile", "league_v8/harness.py", "league_v4/harness.py",
                "physics_v2/engine.py", "physics_v2/_v8_original_engine.py",
                "physics_v8/guard.py", "play/server.py",
            ):
                self.assertTrue((Path(root) / name).is_file(), name)
            self.assertFalse((Path(root) / "league_v6").exists())
            self.assertIn("physics_v8.guard", (Path(root) /
                                                  "physics_v2/engine.py").read_text())
            self.assertEqual((Path(root) / "play/server.py").read_bytes(),
                             (FROZEN / "play/server.py").read_bytes())
            self.assertEqual((Path(root) / "physics_v2/_v8_original_engine.py").read_bytes(),
                             (FROZEN / "physics_v2/engine.py").read_bytes())


if __name__ == "__main__":
    unittest.main()
