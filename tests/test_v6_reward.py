"""Strategic reward checks against the same executable game transition."""

import json
import unittest

from physics_v2.engine import load_task, score, simulate
from physics_v3.schema import parse_shot
from physics_v6.reward import grade_shot, successor_state
from play.server import Game


class V6RewardTests(unittest.TestCase):
    def setUp(self):
        task = load_task(2)
        self.task = {**task, "group": "solids", "turn": 0,
                     "groups": ["solids", "stripes"]}

    def _shot(self, payload):
        shot = parse_shot(json.dumps(payload), self.task)
        system = simulate(self.task, shot.action)
        _, physics = score(self.task, shot.action, system)
        reward, details = grade_shot(self.task, shot, system, physics)
        return shot, system, physics, reward, details

    def test_called_pot_clears_group_and_scores_eight_position(self):
        common = {"intent": "pot", "angle_deg": 114.57, "side_spin": 0,
                  "elevation_deg": 0, "call_ball": "1", "call_pocket": "lc"}
        poor = self._shot(common | {"power": 0.6, "top_spin": 0})
        better = self._shot(common | {"power": 0.5, "top_spin": -0.7})
        self.assertEqual(poor[-1]["reward_kind"], "called_pot")
        self.assertEqual(better[-1]["reward_kind"], "called_pot")
        self.assertEqual(poor[-1]["reward_v3"], better[-1]["reward_v3"])
        self.assertGreater(better[3], poor[3] + 0.05)
        self.assertGreater(better[-1]["successor_opportunity"],
                           poor[-1]["successor_opportunity"] + 0.3)
        successor = successor_state(self.task, *better[:3])
        self.assertEqual(successor["legal_targets"], ["8"])
        self.assertEqual(successor["turn"], 0)
        self.assertEqual(successor["groups"], ["solids", "stripes"])

    def test_legal_safety_quality_depends_on_opponent_opportunity(self):
        common = {"intent": "safety", "power": 0.2, "side_spin": 0,
                  "top_spin": 0, "elevation_deg": 0}
        bad = self._shot(common | {"angle_deg": 118.54450520667572})
        good = self._shot(common | {"angle_deg": 120.54450520667572})
        self.assertEqual(bad[-1]["reward_kind"], "legal_safety")
        self.assertEqual(good[-1]["reward_kind"], "legal_safety")
        self.assertEqual(bad[-1]["reward_v3"], good[-1]["reward_v3"])
        self.assertLess(good[-1]["successor_opportunity"],
                        bad[-1]["successor_opportunity"] - 0.3)
        self.assertGreater(good[3], bad[3] + 0.05)

    def test_successor_matches_playable_game(self):
        actions = [
            {"intent": "pot", "angle_deg": 114.57, "power": 0.5,
             "side_spin": 0, "top_spin": -0.7, "elevation_deg": 0,
             "call_ball": "1", "call_pocket": "lc"},
            {"intent": "safety", "angle_deg": 120.54450520667572,
             "power": 0.2, "side_spin": 0, "top_spin": 0,
             "elevation_deg": 0},
        ]
        for payload in actions:
            with self.subTest(intent=payload["intent"]):
                shot, system, physics, *_ = self._shot(payload)
                successor = successor_state(self.task, shot, system, physics)
                game = Game()
                game.balls = [ball.copy() for ball in self.task["balls"]]
                game.phase = "regular"
                game.placement = "none"
                game.turn = 0
                game.groups = ["solids", "stripes"]
                state = game.play(json.dumps({key: value for key, value in payload.items()
                                              if key != "intent"}),
                                  include_animation=False)
                for field in ("phase", "placement", "groups", "turn", "balls"):
                    self.assertEqual(successor[field], state[field])

    def test_terminal_rewards_stay_exact(self):
        finishing = load_task(9)
        payload = {"intent": "pot", "angle_deg": 65.33499521562149,
                   "power": 0.28, "side_spin": 0, "top_spin": 0,
                   "elevation_deg": 0, "call_ball": "8", "call_pocket": "lb"}
        shot = parse_shot(json.dumps(payload), finishing)
        reward, details = grade_shot(finishing, shot)
        self.assertEqual(reward, 1.0)
        self.assertTrue(details["terminal_win"])
        foul = self._shot({"intent": "safety", "angle_deg": 300, "power": 0.2,
                           "side_spin": 0, "top_spin": 0, "elevation_deg": 0})
        self.assertEqual(foul[-1]["reward_kind"], "foul")
        self.assertEqual(foul[3], 0.0)


if __name__ == "__main__":
    unittest.main()
