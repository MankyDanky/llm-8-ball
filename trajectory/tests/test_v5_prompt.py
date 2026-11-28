import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from physics_v2.engine import legal_targets, valid_cue_position
from physics_v3.harness import evaluate_response as v3_evaluate_response
from physics_v4.tasks import load_task
from physics_v5.harness import evaluate_response as v5_evaluate_response
from physics_v5.packaging import stage_runtime
from physics_v5.planner import build_hints
from physics_v5.prompt import render_prompt
from physics_v5.spec import TEST_COUNT, TRAIN_COUNT, task_spec


ROOT = Path(__file__).resolve().parents[1]


class V5PromptTest(unittest.TestCase):
    def test_full_control_and_canonical_ball_order(self):
        task = load_task(18, "test")
        prompt = render_prompt(task)
        self.assertIn('"angle_deg":number', prompt)
        self.assertIn('"side_spin":number', prompt)
        self.assertIn('"top_spin":number', prompt)
        self.assertIn('"elevation_deg":number', prompt)
        self.assertIn('"cue_x":number', prompt)
        self.assertIn('"cue_y":number', prompt)
        self.assertIn('"call_ball":"id"', prompt)
        self.assertIn('"intent":"safety"', prompt)
        ball_line = next(line for line in prompt.splitlines() if line.startswith("Balls ("))
        order = [piece.split("=")[0] for piece in ball_line.split(": ", 1)[1].split("; ")]
        self.assertEqual(order, ["cue"] + sorted((ball["id"] for ball in task["balls"]
                                                   if ball["id"] != "cue"), key=int))
        self.assertIn("movable starting location", prompt)

    def test_held_out_hints_have_feasible_geometry_and_explicit_placement(self):
        regular = 0
        placement_hints = 0
        for index in range(TEST_COUNT):
            task = load_task(index, "test")
            if task["phase"] != "regular":
                continue
            regular += 1
            for hint in build_hints(task):
                self.assertLess(hint["cut_deg"], 90.0)
                self.assertTrue(hint["ghost_angle_deg"] >= 0)
                self.assertTrue(hint["cue_lane_clear"])
                self.assertTrue(hint["object_lane_clear"])
                self.assertEqual(hint["cue_blockers"], [])
                self.assertEqual(hint["object_blockers"], [])
                if task["placement"] == "anywhere":
                    placement_hints += 1
                    self.assertIn("cue_x", hint)
                    self.assertIn("cue_y", hint)
                    self.assertTrue(valid_cue_position(task, hint["cue_x"],
                                                        hint["cue_y"]))
        self.assertEqual(regular, 272)
        self.assertGreater(placement_hints, 0)

    def test_zero_usable_direct_hints_still_offers_full_shot_controls(self):
        for index in (7, 160):
            task = load_task(index, "test")
            self.assertEqual(build_hints(task, limit=100), [])
            prompt = render_prompt(task)
            self.assertIn("No unobstructed direct-pot hint", prompt)
            self.assertNotIn("Approximate direct-contact geometry", prompt)
            self.assertIn('"angle_deg":number', prompt)
            self.assertIn('"side_spin":number', prompt)
            self.assertIn('"top_spin":number', prompt)
            self.assertIn('"elevation_deg":number', prompt)
            self.assertIn('"intent":"safety"', prompt)
            self.assertIn("legal first contacts=", prompt)

    def test_ball_in_hand_blockers_use_suggested_cue_position(self):
        from physics_v2.engine import TABLE

        object_x, object_y = TABLE.w / 2, TABLE.l / 2
        pocket_x, pocket_y = TABLE.pockets["rt"].center[:2]
        task = {
            "phase": "regular", "placement": "anywhere", "group": "solids",
            "balls": [
                {"id": "cue", "x": (object_x + pocket_x) / 2,
                 "y": (object_y + pocket_y) / 2},
                {"id": "1", "x": object_x, "y": object_y},
                {"id": "8", "x": TABLE.w * 0.2, "y": TABLE.l * 0.2},
            ],
        }
        hint = next(h for h in build_hints(task, limit=12)
                    if h["ball"] == "1" and h["pocket"] == "rt")
        self.assertNotIn("cue", hint["object_blockers"])
        self.assertNotEqual(hint["cue_x"], task["balls"][0]["x"])

    def test_reward_and_action_contract_are_identical(self):
        task = load_task(1, "test")
        target = min(legal_targets(task), key=int)
        shot = {
            "intent": "pot", "angle_deg": 90.0, "power": 0.5,
            "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
            "call_ball": target, "call_pocket": "lb",
        }
        self.assertIs(v5_evaluate_response, v3_evaluate_response)
        self.assertEqual(v5_evaluate_response(json.dumps(shot), task),
                         v3_evaluate_response(json.dumps(shot), task))

    def test_packaged_held_out_data_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as temporary:
            staged = stage_runtime(temporary)
            for name in ("tasks.jsonl", "tasks.index.json"):
                source = ROOT / "physics_v4" / name
                dest = staged / "physics_v4" / name
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(),
                                 hashlib.sha256(dest.read_bytes()).digest())
            self.assertEqual(task_spec(0, "train").split, "train")
            self.assertEqual(task_spec(TEST_COUNT - 1, "test").split, "test")
            with self.assertRaises(ValueError):
                task_spec(TRAIN_COUNT, "train")


if __name__ == "__main__":
    unittest.main()
