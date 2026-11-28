"""Check the versioned observation against the actual physics contract."""

from __future__ import annotations

import copy
import unittest

from physics_v2.engine import RADIUS, TABLE, valid_cue_position
from physics_v3 import prompt as v3
from physics_v3.planner import build_hints as old_hints
from physics_v3.schema import parse_shot
from physics_v3.tasks import load_task as load_v3_task
from physics_v4.tasks import load_task
from physics_v7 import prompt as v7
from physics_v7.planner import build_hints as new_hints


class ExactGeometryPromptTests(unittest.TestCase):
    def test_state_coordinates_and_pocket_centers_keep_source_precision(self):
        task = load_task(1, "train")
        lines = v7.render_prompt(task).splitlines()
        balls = next(line for line in lines if line.startswith("Balls: "))
        pockets = next(line for line in lines if line.startswith("Table width="))
        for ball in task["balls"]:
            self.assertIn(f"{ball['id']}=({ball['x']:.5f},{ball['y']:.5f})", balls)
        for name, pocket in TABLE.pockets.items():
            self.assertIn(f"{name}=({pocket.center[0]:.6f},{pocket.center[1]:.6f})",
                          pockets)
        self.assertNotEqual(balls, next(line for line in v3.render_prompt(task).splitlines()
                                        if line.startswith("Balls: ")))

    def test_cue_placement_text_matches_engine_bounds_and_clearance(self):
        for task in (load_task(0, "train"), load_task(1, "train")):
            if task["phase"] == "regular":
                task = copy.deepcopy(task)
                task["placement"] = "anywhere"
            text = v7.render_prompt(task)
            self.assertIn("the listed cue position is movable", text.lower())
            self.assertIn(f"{RADIUS:.6f} < cue_x < {TABLE.w - RADIUS:.6f}", text)
            self.assertIn(f"{RADIUS:.6f} < cue_y < {TABLE.l - RADIUS:.6f}", text)
            self.assertIn(f"distance from every object-ball center >= {2 * RADIUS + 0.001:.6f} m",
                          text)
            if task["phase"] == "break":
                self.assertIn(f"cue_y < {TABLE.l / 4:.6f}", text)
            else:
                self.assertNotIn("; cue_y < ", text)
            self.assertFalse(valid_cue_position(task, RADIUS, RADIUS))
            self.assertTrue(valid_cue_position(task, RADIUS + 0.0001,
                                                RADIUS + 0.0001))

    def test_action_shape_and_fixed_cue_hints_remain_v3(self):
        task = load_task(1, "train")
        old = v3.render_prompt(task).splitlines()
        new = v7.render_prompt(task).splitlines()
        self.assertEqual(v7.SYSTEM_PROMPT, v3.SYSTEM_PROMPT)
        self.assertEqual(new[:4], old[:4])
        self.assertEqual(new_hints(task), old_hints(task))
        self.assertEqual(new[7:], old[7:])

    def test_regular_foul_rule_includes_rail_and_eight_call(self):
        task = load_task(1, "train")
        text = v7.render_prompt(task)
        self.assertIn("after that contact, some ball must hit a rail or an object ball must be pocketed", text)
        self.assertIn("call_pocket must match the 8's actual pocket", text)
        self.assertIn("wrong pocket, or during any foul loses the game", text)

    def test_relocated_cue_is_not_a_stale_object_lane_blocker(self):
        task = load_v3_task(32, "train")
        original = next(ball for ball in task["balls"] if ball["id"] == "cue")
        self.assertFalse(valid_cue_position(task, original["x"], original["y"]))
        old = next(hint for hint in old_hints(task, limit=100)
                   if (hint["ball"], hint["pocket"]) == ("11", "rb"))
        new = next(hint for hint in new_hints(task, limit=100)
                   if (hint["ball"], hint["pocket"]) == ("11", "rb"))
        self.assertIn("cue", old["object_blockers"])
        self.assertNotIn("cue", new["object_blockers"])
        self.assertTrue(new["object_lane_clear"])
        self.assertTrue(valid_cue_position(task, new["cue_x"], new["cue_y"]))
        self.assertIn(f"cue=({new['cue_x']:.6f},{new['cue_y']:.6f})",
                      v7.render_prompt(task))

    def test_every_ball_in_hand_hint_has_a_replayable_legal_placement(self):
        task = load_v3_task(32, "train")
        old = old_hints(task, limit=100)
        new = new_hints(task, limit=100)
        self.assertTrue(any("cue_x" not in hint for hint in old))
        self.assertLess(len(new), len(old))
        for hint in new:
            self.assertTrue(valid_cue_position(task, hint["cue_x"], hint["cue_y"]))
            parse_shot(
                '{"intent":"pot","angle_deg":90,"power":0.5,'
                '"side_spin":0,"top_spin":0,"elevation_deg":0,'
                f'"cue_x":{hint["cue_x"]},"cue_y":{hint["cue_y"]},'
                f'"call_ball":"{hint["ball"]}","call_pocket":"{hint["pocket"]}"}}',
                task,
            )


if __name__ == "__main__":
    unittest.main()
