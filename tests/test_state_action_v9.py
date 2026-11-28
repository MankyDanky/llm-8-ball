"""Contract tests for the isolated optional relative-aim shot format."""

from __future__ import annotations

import json
import math
import unittest

from physics_v2.engine import RADIUS, TABLE
from physics_v3.schema import parse_shot as parse_v3_shot
from league_v4.harness import new_game, observation as v4_observation
from state_action_v9.prompt import observation, render_prompt
from state_action_v9.schema import parse_shot


def task(*, placement: str = "none", phase: str = "regular") -> dict:
    return {
        "phase": phase, "placement": placement, "group": "open",
        "balls": [
            {"id": "cue", "x": TABLE.w * 0.36, "y": TABLE.l * 0.22},
            {"id": "1", "x": TABLE.w * 0.58, "y": TABLE.l * 0.59},
            {"id": "8", "x": TABLE.w * 0.72, "y": TABLE.l * 0.75},
        ],
    }


def pot(**overrides) -> dict:
    return {
        "intent": "pot", "angle_deg": 67.4321, "power": 0.74321,
        "side_spin": -0.3, "top_spin": 0.5, "elevation_deg": 13.25,
        "call_ball": "1", "call_pocket": "rt", **overrides,
    }


class RelativeAimTests(unittest.TestCase):
    def parse(self, shot: dict, state: dict | None = None):
        return parse_shot(json.dumps(shot), state or task())

    def test_absolute_format_keeps_v3_action_and_every_control(self):
        state = task(placement="anywhere")
        shot = pot(cue_x=TABLE.w * 0.28, cue_y=TABLE.l * 0.32,
                   angle_deg=-720.125, power=1.0,
                   side_spin=0.65, top_spin=-0.65, elevation_deg=89.999)
        self.assertEqual(self.parse(shot, state),
                         parse_v3_shot(json.dumps(shot), state))

    def test_all_six_pocket_ghost_lines_are_exactly_equivalent(self):
        state = task()
        cue, target = state["balls"][:2]
        for pocket_id, pocket in TABLE.pockets.items():
            with self.subTest(pocket_id=pocket_id):
                dx = float(pocket.center[0]) - target["x"]
                dy = float(pocket.center[1]) - target["y"]
                distance = math.hypot(dx, dy)
                ghost_x = target["x"] - 2 * RADIUS * dx / distance
                ghost_y = target["y"] - 2 * RADIUS * dy / distance
                base = math.degrees(math.atan2(ghost_y - cue["y"],
                                               ghost_x - cue["x"])) % 360
                for offset in (0.0, -2.125, 183.375):
                    relative = pot(call_pocket=pocket_id)
                    relative.pop("angle_deg")
                    relative["aim_offset_deg"] = offset
                    absolute = pot(call_pocket=pocket_id,
                                   angle_deg=(base + offset) % 360)
                    self.assertEqual(self.parse(relative).action,
                                     self.parse(absolute).action)

    def test_ball_in_hand_uses_new_cue_position_and_can_aim_anywhere(self):
        state = task(placement="anywhere")
        x, y = TABLE.w * 0.18, TABLE.l * 0.37
        relative = pot(cue_x=x, cue_y=y)
        relative.pop("angle_deg")
        relative["aim_offset_deg"] = 73.0
        parsed = self.parse(relative, state)
        self.assertAlmostEqual(parsed.action.cue_x, x)
        self.assertAlmostEqual(parsed.action.cue_y, y)
        self.assertEqual(parsed.action.power, relative["power"])
        self.assertEqual(parsed.action.side_spin, relative["side_spin"])
        self.assertEqual(parsed.action.top_spin, relative["top_spin"])
        self.assertEqual(parsed.action.elevation_deg, relative["elevation_deg"])
        # A finite offset covers the same 360° action space as an absolute aim.
        for desired in (0.0, 45.5, 180.0, 359.999):
            candidate = relative | {"aim_offset_deg":
                                    relative["aim_offset_deg"] + desired - parsed.action.angle_deg}
            self.assertAlmostEqual(self.parse(candidate, state).action.angle_deg,
                                   desired, places=8)

    def test_rejects_ambiguous_and_invalid_relative_references(self):
        relative = pot()
        relative.pop("angle_deg")
        relative["aim_offset_deg"] = 0.0
        for bad in (pot(aim_offset_deg=0),
                    {key: value for key, value in pot().items() if key != "angle_deg"},
                    relative | {"call_ball": "8"},
                    relative | {"call_pocket": "other"},
                    relative | {"aim_offset_deg": True},
                    relative | {"aim_offset_deg": float("nan")},
                    relative | {"intent": "safety"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(bad)
        with self.assertRaisesRegex(ValueError, "only for regular called pots"):
            self.parse(relative, task(placement="behind_line", phase="break"))
        with self.assertRaisesRegex(ValueError, "Both finite cue_x and cue_y"):
            self.parse(relative, task(placement="anywhere"))
        with self.assertRaisesRegex(ValueError, "Duplicate shot field"):
            parse_shot('{"aim_offset_deg":0,"aim_offset_deg":1}', task())

    def test_safety_break_and_full_state_remain_available(self):
        safety = pot(intent="safety")
        safety.pop("call_ball")
        safety.pop("call_pocket")
        self.assertEqual(self.parse(safety), parse_v3_shot(json.dumps(safety), task()))
        breaking = pot(intent="break", cue_x=TABLE.w / 2, cue_y=TABLE.l * 0.18)
        breaking.pop("call_ball")
        breaking.pop("call_pocket")
        state = task(placement="behind_line", phase="break")
        self.assertEqual(self.parse(breaking, state),
                         parse_v3_shot(json.dumps(breaking), state))
        regular_prompt = render_prompt(task())
        for field in ('"angle_deg":number', '"side_spin":number',
                      '"top_spin":number', '"elevation_deg":number',
                      '"intent":"safety"', "Balls: ", "Pocket centers:",
                      "aim_offset_deg"):
            self.assertIn(field, regular_prompt)
        self.assertNotIn("aim_offset_deg", render_prompt(state))

    def test_full_match_header_and_state_are_unchanged(self):
        game = new_game(0, "test")
        original = v4_observation(game, 7)
        candidate = observation(game, 7)
        self.assertEqual(candidate.splitlines()[0], original.splitlines()[0])
        original_lines = original.splitlines()
        candidate_lines = candidate.splitlines()
        self.assertEqual(candidate_lines[2:-1], original_lines[2:])
        self.assertIn("aim_offset_deg", candidate_lines[-1])


if __name__ == "__main__":
    unittest.main()
