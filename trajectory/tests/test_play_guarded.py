"""The live playable game uses guarded v8 physics for the failed cushion shot."""

import json
import unittest

import play.server as live
from physics_v8 import guard


class LiveGuardedPhysicsTest(unittest.TestCase):
    def test_failed_cushion_shot_completes_through_game_with_animation(self) -> None:
        self.assertIs(live.simulate, guard.simulate)
        self.assertIs(live.score, guard.score)

        game = live.Game(shot_spec="v3", bot_prompt="league-v4")
        game.phase = "regular"
        game.placement = "none"
        game.groups = ["stripes", "solids"]
        game.turn = 0
        game.balls = [
            {"id": name, "x": x, "y": y}
            for name, x, y in (
                ("cue", 0.03433, 0.10797), ("5", 0.35041, 1.63901),
                ("6", 0.19402, 1.91380), ("7", 0.03146, 0.01219),
                ("8", 0.45865, 1.93610), ("9", 0.00667, 1.93446),
                ("11", 0.03570, 1.98370),
            )
        ]
        shot = {
            "angle_deg": 90.1, "power": 0.08, "side_spin": 0,
            "top_spin": 0.1, "elevation_deg": 0,
            "call_ball": "9", "call_pocket": "lt",
        }
        state = game.play(json.dumps(shot))

        self.assertEqual(state["last"]["ignored_separating_cushion_events"], 1)
        self.assertEqual(state["last"]["first_hit"], "9")
        self.assertEqual(state["last"]["pocketed"], ["11", "9"])
        self.assertTrue(state["last"]["called_pot"])
        self.assertFalse(state["last"]["foul"])
        self.assertEqual(state["turn"], 0)
        self.assertEqual(len(state["history"]), 1)
        self.assertGreater(len(state["animation"]["frames"]), 100)


if __name__ == "__main__":
    unittest.main()
