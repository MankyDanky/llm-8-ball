"""Checks that the training action schema maps to playable pool turns."""

import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "physics_v2"))

from engine import Action, TABLE, TASKS, legal_targets, load_task, render_prompt, score, simulate, validate_task  # noqa: E402


class ExpandedPoolTest(unittest.TestCase):
    def test_task_coverage_and_geometry(self):
        tasks = [json.loads(line) for line in TASKS.read_text().splitlines()]
        self.assertEqual(len(tasks), 2000)
        self.assertEqual({t["id"] for t in tasks}, set(range(2000)))
        self.assertTrue(any(t["phase"] == "break" and len(t["balls"]) == 16 for t in tasks))
        self.assertTrue(any(t["placement"] == "anywhere" for t in tasks))
        self.assertTrue(any(t["group"] == "open" and t["phase"] == "regular" for t in tasks))
        self.assertTrue(any(t["phase"] == "regular" and len(t["balls"]) >= 14 for t in tasks))
        self.assertTrue(any(legal_targets(t) == {"8"} for t in tasks))
        for task in tasks:
            validate_task(task)

    def test_continuous_controls_and_break(self):
        task = load_task(0)
        raw = json.dumps({"angle_deg": 450.25, "power": 0.91, "side_spin": 0.4,
                          "top_spin": -0.4, "elevation_deg": 18,
                          "cue_x": TABLE.w / 2, "cue_y": TABLE.l * 0.19})
        action = Action.parse(raw, task)
        self.assertAlmostEqual(action.angle_deg, 90.25)
        self.assertEqual(action.elevation_deg, 18)
        reward, details = score(task, action)
        self.assertTrue(0 <= reward <= 1)
        self.assertGreater(details["event_count"], 0)
        invalid = json.loads(raw)
        invalid["cue_y"] = 1.0
        with self.assertRaises(ValueError):
            Action.parse(json.dumps(invalid), task)

    def test_elevation_changes_physics(self):
        task = load_task(2)
        flat = simulate(task, Action(120, 0.55, 0.2, -0.2, 0))
        raised = simulate(task, Action(120, 0.55, 0.2, -0.2, 30))
        a = flat.balls["cue"].state.rvw[0][:2]
        b = raised.balls["cue"].state.rvw[0][:2]
        self.assertGreater(float(((a - b) ** 2).sum()), 0.0001)

    def test_ball_in_hand_and_optional_call(self):
        task = load_task(1)
        cue = next(b for b in task["balls"] if b["id"] == "cue")
        raw = json.dumps({"angle_deg": -45, "power": 0.5, "cue_x": cue["x"], "cue_y": cue["y"],
                          "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                          "call_ball": 1, "call_pocket": "invalid"})
        action = Action.parse(raw, task)
        self.assertAlmostEqual(action.angle_deg, 315)
        self.assertIsNone(action.call_pocket)
        self.assertAlmostEqual(action.cue_x, cue["x"])

    def test_prose_before_final_json_shot(self):
        task = load_task(2)
        raw = ('The ghost-ball angle is about 115 degrees. '
               '{"angle_deg":90,"power":0.8} is only an example.\n'
               '```json\n{"angle_deg":114.57,"power":0.25,"side_spin":0,'
               '"top_spin":0,"elevation_deg":0,"call_ball":"1",'
               '"call_pocket":"lc"}\n```')
        action = Action.parse(raw, task)
        self.assertAlmostEqual(action.angle_deg, 114.57)
        self.assertEqual(action.call_ball, "1")
        with self.assertRaisesRegex(ValueError, "No complete JSON shot"):
            Action.parse("Aim a bit left; no shot chosen.", task)

    def test_called_pocket_removes_ball_from_playable_game(self):
        from play.server import Game

        task = load_task(2)
        shot = {"angle_deg": 114.57008465493118, "power": 0.25,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                "call_ball": "1", "call_pocket": "lc"}
        action = Action.parse(json.dumps(shot), task)
        reward, details = score(task, action)
        self.assertEqual(details["pocket_events"], [("1", "lc")])
        self.assertEqual(details["pocketed"], ["1"])
        self.assertTrue(details["called_pot"])
        self.assertFalse(details["foul"])
        self.assertGreater(reward, 0.8)
        self.assertLess(details["event_count"], 500)

        game = Game()
        game.balls = task["balls"]
        game.phase = "regular"
        game.placement = "none"
        state = game.play(json.dumps(shot))
        self.assertNotIn("1", {ball["id"] for ball in state["balls"]})
        self.assertNotIn("1", {ball[0] for ball in state["animation"]["frames"][-1][1]})
        self.assertEqual(state["turn"], 0)
        self.assertEqual(state["groups"], ["solids", "stripes"])
        self.assertEqual(len(state["pockets"]), 6)
        self.assertEqual(state["history"], [state["last"]])
        self.assertEqual(state["last"]["phase_before"], "regular")
        self.assertEqual(state["last"]["legal_targets_before"], ["1", "12", "14"])
        fast_game = Game()
        fast_game.balls = task["balls"]
        fast_game.phase = "regular"
        fast_game.placement = "none"
        fast_state = fast_game.play(json.dumps(shot), include_animation=False)
        self.assertNotIn("animation", fast_state)
        self.assertEqual(fast_state["balls"], state["balls"])
        self.assertEqual(fast_state["last"], state["last"])
        prose_game = Game()
        prose_game.balls = task["balls"]
        prose_game.phase = "regular"
        prose_game.placement = "none"
        prose_state = prose_game.play("Aim at the left side pocket.\n" + json.dumps(shot),
                                      include_animation=False)
        self.assertEqual(prose_state["last"], state["last"])

    def test_bot_receives_its_group_and_legal_targets(self):
        from play.server import Game

        game = Game()
        game.phase = "regular"
        game.placement = "none"
        game.turn = 1
        game.groups = ["solids", "stripes"]
        game.balls = [
            {"id": "cue", "x": 0.5, "y": 0.4},
            {"id": "2", "x": 0.3, "y": 1.1},
            {"id": "10", "x": 0.7, "y": 1.1},
            {"id": "8", "x": 0.5, "y": 1.5},
        ]
        state = game.state()
        self.assertEqual(state["legal_targets_by_player"], [["2"], ["10"]])
        self.assertEqual(state["legal_targets"], ["10"])
        prompt = render_prompt(game.task())
        self.assertIn("group: stripes", prompt)
        self.assertIn("Legal first-contact balls: 10", prompt)
        self.assertEqual(game.bot_action()["call_ball"], "10")
        game.balls = [ball for ball in game.balls if ball["id"] != "10"]
        self.assertEqual(game.state()["legal_targets"], ["8"])

    def test_wrong_group_first_contact_is_a_foul(self):
        task = {"id": 0, "phase": "regular", "placement": "none", "group": "solids",
                "balls": [{"id": "cue", "x": 0.5, "y": 0.4},
                          {"id": "2", "x": 0.2, "y": 1.1},
                          {"id": "10", "x": 0.5, "y": 0.8},
                          {"id": "8", "x": 0.5, "y": 1.5}]}
        _, details = score(task, Action(90, 0.4, 0, 0))
        self.assertEqual(details["first_hit"], "10")
        self.assertTrue(details["foul"])

    def test_eight_ball_winner_and_loss_messages(self):
        from play.server import Game

        base = load_task(2)
        shot = {"angle_deg": 114.57008465493118, "power": 0.25,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                "call_ball": "8", "call_pocket": "lc"}
        for remaining_solid, expected_winner in ((False, 0), (True, 1)):
            with self.subTest(remaining_solid=remaining_solid):
                game = Game()
                game.phase = "regular"
                game.placement = "none"
                game.groups = ["solids", "stripes"]
                game.balls = [dict(ball) for ball in base["balls"] if ball["id"] != "8"]
                for ball in game.balls:
                    if ball["id"] == "1":
                        ball["id"] = "8"
                    elif remaining_solid and ball["id"] == "12":
                        ball["id"] = "2"
                state = game.play(json.dumps(shot))
                self.assertEqual(state["winner"], expected_winner)
                self.assertIn(("8", "lc"), state["last"]["pocket_events"])
                self.assertEqual(state["last"]["foul"], remaining_solid)
                self.assertNotIn("won", state["message"].lower())
                self.assertEqual(state["legal_targets_by_player"][0],
                                 [] if not remaining_solid else ["2"])
                self.assertEqual(state["history"][-1]["winner_after"], expected_winner)
                game.reset()
                self.assertEqual(game.state()["history"], [])

    def test_eight_ball_scratch_awards_opponent_and_shows_reason(self):
        from play.server import Game

        game = Game()
        game.phase = "regular"
        game.placement = "none"
        game.groups = ["solids", "stripes"]
        game.balls = [dict(ball) for ball in load_task(2)["balls"] if ball["id"] != "8"]
        for ball in game.balls:
            if ball["id"] == "1":
                ball["id"] = "8"
        shot = {"angle_deg": 114.57008465493118, "power": 0.35,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                "call_ball": "8", "call_pocket": "lc"}
        state = game.play(json.dumps(shot), include_animation=False)
        self.assertEqual(state["winner"], 1)
        self.assertEqual(state["message"], "You scratched while pocketing the 8.")
        self.assertTrue(state["last"]["scratch"])
        self.assertTrue(state["last"]["foul"])
        self.assertEqual(state["last"]["winner_after"], 1)
        self.assertEqual(state["legal_targets_by_player"], [[], ["12", "14"]])
        self.assertIn("cue", {ball["id"] for ball in state["balls"]})

    def test_open_table_with_only_eight_has_legal_target(self):
        task = load_task(2)
        task["balls"] = [ball for ball in task["balls"] if ball["id"] in {"cue", "8"}]
        self.assertEqual(legal_targets(task), {"8"})

    def test_match_turns_reuse_training_schema(self):
        from play.server import Game
        from generate import make_break
        game = Game()
        game.balls = make_break(0, random.Random(812))["balls"]
        cue = next(b for b in game.balls if b["id"] == "cue")
        state = game.play(json.dumps({"angle_deg": 90, "power": 0.9,
                                      "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                                      "cue_x": cue["x"], "cue_y": cue["y"]}))
        self.assertEqual(state["phase"], "regular")
        validate_task(game.task())
        self.assertIn(state["turn"], (0, 1))
        animation = state["animation"]
        self.assertEqual(animation["player"], 0)
        self.assertGreater(animation["duration"], 1)
        self.assertGreater(len(animation["frames"]), 30)
        self.assertEqual(animation["frames"][0][0], 0)
        self.assertAlmostEqual(animation["frames"][-1][0], animation["duration"], places=3)
        self.assertNotEqual(animation["frames"][0][1], animation["frames"][10][1])
        final_positions = {ball[0]: ball[1:] for ball in animation["frames"][-1][1]}
        for ball in state["balls"]:
            if ball["id"] in final_positions:
                self.assertAlmostEqual(ball["x"], final_positions[ball["id"]][0], places=4)
                self.assertAlmostEqual(ball["y"], final_positions[ball["id"]][1], places=4)


if __name__ == "__main__":
    unittest.main()
