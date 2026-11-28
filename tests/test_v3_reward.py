"""The shot curriculum should reward the same outcomes as the playable game."""

import json
import unittest

from physics_v2.engine import load_task
from physics_v3.reward import grade_shot
from physics_v3.schema import parse_shot
from play.server import Game


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.task = load_task(2)
        self.pot = {
            "intent": "pot", "angle_deg": 114.57008465493118,
            "power": 0.28, "side_spin": 0, "top_spin": 0,
            "elevation_deg": 0, "call_ball": "1", "call_pocket": "lc",
        }

    def test_called_pot_retains_turn_and_dominates_uncalled_same_shot(self):
        called = parse_shot(json.dumps(self.pot), self.task)
        called_reward, called_details = grade_shot(self.task, called)
        self.assertEqual(called_details["reward_kind"], "called_pot")
        self.assertTrue(called_details["called_pot"])
        self.assertGreaterEqual(called_reward, 0.78)

        safety_payload = {k: v for k, v in self.pot.items()
                          if k not in {"call_ball", "call_pocket"}}
        safety_payload["intent"] = "safety"
        safety = parse_shot(json.dumps(safety_payload), self.task)
        safety_reward, safety_details = grade_shot(self.task, safety)
        self.assertEqual(safety_details["pocketed"], called_details["pocketed"])
        self.assertEqual(safety_details["reward_kind"], "legal_safety")
        self.assertLess(safety_reward, 0.10)
        self.assertGreater(called_reward - safety_reward, 0.65)

        # Use the game transition as the authority for the turn rule.
        for payload, retains_turn in ((self.pot, True), (safety_payload, False)):
            game = Game()
            game.balls = self.task["balls"]
            game.phase = "regular"
            game.placement = "none"
            game.groups = ["open", "open"]
            game.play(json.dumps({k: v for k, v in payload.items() if k != "intent"}),
                      include_animation=False)
            self.assertEqual(game.turn == 0, retains_turn)

    def test_foul_receives_zero_and_legal_contact_is_small(self):
        foul_payload = self.pot | {"angle_deg": 294.57}
        foul_reward, foul_details = grade_shot(
            self.task, parse_shot(json.dumps(foul_payload), self.task))
        self.assertEqual(foul_details["reward_kind"], "foul")
        self.assertEqual(foul_reward, 0)

        miss_payload = self.pot | {"angle_deg": 120.0}
        miss_reward, miss_details = grade_shot(
            self.task, parse_shot(json.dumps(miss_payload), self.task))
        self.assertFalse(miss_details["foul"])
        self.assertEqual(miss_details["reward_kind"], "missed_call")
        self.assertLessEqual(miss_reward, 0.24)

    def test_called_eight_wins_and_early_eight_loses(self):
        finishing = load_task(9)
        shot = {
            "intent": "pot", "angle_deg": 65.33499521562149,
            "power": 0.28, "side_spin": 0, "top_spin": 0,
            "elevation_deg": 0, "call_ball": "8", "call_pocket": "lb",
        }
        win_reward, win_details = grade_shot(
            finishing, parse_shot(json.dumps(shot), finishing))
        self.assertEqual(win_reward, 1.0)
        self.assertTrue(win_details["terminal_win"])

        early = dict(finishing)
        early["balls"] = finishing["balls"] + [
            {"id": "1", "x": 0.10, "y": 1.70}]
        # 8 cannot be called with an own-group ball left. Use a legal call and
        # verify that pocketing the 8 anyway is a terminal loss.
        shot["call_ball"], shot["call_pocket"] = "1", "rt"
        loss_reward, loss_details = grade_shot(
            early, parse_shot(json.dumps(shot), early))
        self.assertEqual(loss_reward, 0.0)
        self.assertTrue(loss_details["terminal_loss"])
        self.assertEqual(loss_details["reward_kind"], "foul")

    def test_legal_break_is_lower_than_called_pot(self):
        break_task = load_task(0)
        payload = {
            "intent": "break", "angle_deg": 90, "power": 0.9,
            "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
            "cue_x": 0.4953, "cue_y": 0.3764,
        }
        result, details = grade_shot(
            break_task, parse_shot(json.dumps(payload), break_task))
        self.assertFalse(details["foul"])
        self.assertEqual(details["reward_kind"], "legal_break")
        self.assertGreaterEqual(result, 0.18)
        self.assertLessEqual(result, 0.50)


if __name__ == "__main__":
    unittest.main()
