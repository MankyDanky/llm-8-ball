"""Planner observations should help aim without narrowing legal actions."""

import json
import unittest

from physics_v2.engine import TABLE, valid_cue_position
from physics_v3.planner import build_hints


class PlannerTests(unittest.TestCase):
    def test_straight_in_shot_and_deterministic_order(self):
        task = {
            "phase": "regular", "placement": "none", "group": "solids",
            "balls": [
                {"id": "cue", "x": 0.30, "y": 0.70},
                {"id": "1", "x": 0.30, "y": 1.20},
                {"id": "8", "x": 0.65, "y": 1.70},
                {"id": "9", "x": 0.75, "y": 0.45},
            ],
        }
        first = build_hints(task, limit=100)
        json.dumps(first)
        self.assertEqual(first, build_hints(task, limit=100))
        self.assertEqual(len(first), len(TABLE.pockets))
        self.assertTrue(all(hint["ball"] == "1" for hint in first))
        self.assertEqual({hint["pocket"] for hint in first}, set(TABLE.pockets))
        target = next(hint for hint in first if hint["pocket"] == "lt")
        self.assertTrue(0 <= target["ghost_angle_deg"] < 360)
        self.assertTrue(0 <= target["cut_deg"] <= 180)
        self.assertGreater(target["object_distance"], 0)
        self.assertNotIn("cue_x", target)
        self.assertNotIn("cue_y", target)

    def test_ball_in_hand_suggests_legal_optional_placement(self):
        task = {
            "phase": "regular", "placement": "anywhere", "group": "stripes",
            "balls": [
                {"id": "cue", "x": 0.50, "y": 0.25},
                {"id": "9", "x": 0.50, "y": 1.25},
                {"id": "8", "x": 0.30, "y": 1.65},
                {"id": "1", "x": 0.75, "y": 0.60},
            ],
        }
        hints = build_hints(task, limit=100)
        self.assertEqual(len(hints), len(TABLE.pockets))
        self.assertTrue(all(hint["ball"] == "9" for hint in hints))
        for hint in hints:
            if "cue_x" in hint:
                self.assertTrue(valid_cue_position(task, hint["cue_x"], hint["cue_y"]))
        self.assertTrue(any("cue_x" in hint for hint in hints))

    def test_blockers_and_break(self):
        task = {
            "phase": "regular", "placement": "none", "group": "solids",
            "balls": [
                {"id": "cue", "x": 0.50, "y": 0.30},
                {"id": "1", "x": 0.50, "y": 1.20},
                {"id": "2", "x": 0.50, "y": 0.70},
                {"id": "8", "x": 0.70, "y": 1.75},
            ],
        }
        hint = next(h for h in build_hints(task, limit=100)
                    if h["ball"] == "1" and h["pocket"] == "lt")
        self.assertIn("2", hint["cue_blockers"])
        self.assertFalse(hint["cue_lane_clear"])
        self.assertEqual(build_hints(task | {"phase": "break"}), [])
        self.assertEqual(build_hints(task, limit=0), [])
        with self.assertRaises(ValueError):
            build_hints(task, limit=-1)


if __name__ == "__main__":
    unittest.main()
