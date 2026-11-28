"""Post-break league openings and cloud packaging are paired and disjoint."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from league_v4.harness import episode_identity, new_game, observation
from league_v4.openings import (TEST_OPENINGS, TRAIN_OPENINGS,
                                geometry_hash, verify_openings)
from league_v4.packaging import stage_runtime
from league_v4.spec import build_spec, task_spec
from match_cloud_v4.snapshots import verify_snapshots


class PostBreakLeagueTests(unittest.TestCase):
    def test_openings_are_varied_and_separate_from_match_evaluation(self):
        rows = verify_openings()
        self.assertEqual(len(rows), TRAIN_OPENINGS + TEST_OPENINGS)
        train = {row["state_sha256"] for row in rows.values() if row["split"] == "train"}
        test = {row["state_sha256"] for row in rows.values() if row["split"] == "test"}
        match = {row["state_sha256"] for row in verify_snapshots()}
        self.assertFalse(train & test)
        self.assertFalse((train | test) & match)
        league_geometries = {geometry_hash(row["balls"]) for row in rows.values()}
        self.assertEqual(len(league_geometries), len(rows))
        match_geometries = {geometry_hash(row["balls"]) for row in verify_snapshots()}
        self.assertFalse(league_geometries & match_geometries)
        root = Path(__file__).resolve().parents[1]
        with (root / "physics_v4" / "tasks.jsonl").open() as handle:
            shot_geometries = {
                geometry_hash(row["balls"])
                for line in handle if (row := json.loads(line))["phase"] == "regular"
            }
        self.assertFalse(league_geometries & shot_geometries)

    def test_both_seats_use_the_same_regular_opening(self):
        self.assertEqual(episode_identity(0, "train"), (780_000_000, 0))
        self.assertEqual(episode_identity(1, "train"), (780_000_000, 1))
        self.assertNotEqual(episode_identity(0, "train")[0],
                            episode_identity(0, "test")[0])
        first, second = new_game(0, "train"), new_game(1, "train")
        self.assertEqual(first.balls, second.balls)
        self.assertEqual(first.opening_sha256, second.opening_sha256)
        self.assertEqual(first.phase, "regular")
        self.assertEqual(first.placement, "none")
        self.assertEqual(first.groups, ["open", "open"])
        self.assertEqual(first.turn, 0)

    def test_open_table_observation_does_not_assign_a_group(self):
        game = new_game(0, "test")
        prompt = observation(game, 0)
        self.assertIn("The table is open; a legal called pot assigns groups", prompt)
        self.assertIn("Solids remaining:", prompt)
        self.assertIn("stripes remaining:", prompt)
        self.assertNotIn("Your remaining group balls:", prompt)

    def test_staged_runtime_imports_openings_and_spec_pairs_seats(self):
        spec = build_spec(train_games=4, test_games=2)
        self.assertEqual(len(spec.tasks), 6)
        self.assertEqual([task.split for task in spec.tasks],
                         ["train"] * 4 + ["test"] * 2)
        self.assertIn("league_v4/harness.py", task_spec(0, "train").run_command)
        with self.assertRaisesRegex(ValueError, "at most 1000"):
            build_spec(train_games=1002, test_games=80)
        with tempfile.TemporaryDirectory() as temporary:
            root = stage_runtime(temporary)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root) + os.pathsep + str(root / "physics_v2")
            result = subprocess.run(
                [sys.executable, "-c",
                 "from league_v4.harness import new_game; "
                 "g=new_game(0,'train'); print(g.task()['phase'],len(g.balls))"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertTrue(result.stdout.startswith("regular "))


if __name__ == "__main__":
    unittest.main()
