"""Contract checks for strict shots with all game controls available."""

import json
import unittest

from physics_v2.engine import TABLE
from physics_v3.prompt import render_prompt
from physics_v3.schema import parse_shot


def task(*, phase="regular", placement="none", group="solids"):
    return {
        "id": 0, "phase": phase, "placement": placement, "group": group,
        "balls": [
            {"id": "cue", "x": TABLE.w / 2, "y": TABLE.l * 0.2},
            {"id": "1", "x": TABLE.w / 2, "y": TABLE.l * 0.55},
            {"id": "8", "x": TABLE.w * 0.75, "y": TABLE.l * 0.7},
        ],
    }


def shot(**extra):
    return {
        "intent": "pot", "angle_deg": 90.0, "power": 0.7,
        "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
        "call_ball": "1", "call_pocket": "lt", **extra,
    }


class StrictShotSchemaTests(unittest.TestCase):
    def parse(self, data, state=None):
        return parse_shot(json.dumps(data), state or task())

    def test_prompt_preserves_elevation_without_claiming_airborne_jumps(self):
        prompt = render_prompt(task())
        self.assertIn("Elevation 0..<90°", prompt)
        self.assertIn("does not produce airborne jump shots", prompt)
        self.assertIn("banks", prompt)
        self.assertIn("kicks", prompt)

    def test_full_physical_controls_and_called_pot(self):
        parsed = self.parse(shot(angle_deg=-360.25, power=1.0,
                                 side_spin=0.65, top_spin=-0.65,
                                 elevation_deg=89.999))
        self.assertEqual(parsed.intent, "pot")
        self.assertAlmostEqual(parsed.action.angle_deg, 359.75)
        self.assertEqual(parsed.action.power, 1.0)
        self.assertEqual(parsed.action.side_spin, 0.65)
        self.assertEqual(parsed.action.top_spin, -0.65)
        self.assertEqual(parsed.action.elevation_deg, 89.999)
        self.assertEqual((parsed.action.call_ball, parsed.action.call_pocket), ("1", "lt"))
        self.assertEqual(list(parsed.payload), ["intent", "angle_deg", "power", "side_spin",
                                                "top_spin", "elevation_deg", "call_ball", "call_pocket"])
        self.assertAlmostEqual(parsed.payload["angle_deg"], 359.75)

    def test_ball_in_hand_requires_coordinates_and_preserves_them(self):
        state = task(placement="anywhere")
        with self.assertRaisesRegex(ValueError, "Both cue_x and cue_y"):
            self.parse(shot(), state)
        parsed = self.parse(shot(cue_x=TABLE.w * 0.3, cue_y=TABLE.l * 0.25), state)
        self.assertAlmostEqual(parsed.action.cue_x, TABLE.w * 0.3)
        self.assertAlmostEqual(parsed.action.cue_y, TABLE.l * 0.25)
        with self.assertRaisesRegex(ValueError, "Cue placement is unavailable"):
            self.parse(shot(cue_x=TABLE.w * 0.3, cue_y=TABLE.l * 0.25))

    def test_break_uses_full_controls_without_call(self):
        state = task(phase="break", placement="behind_line", group="open")
        data = shot(intent="break", cue_x=TABLE.w * 0.4, cue_y=TABLE.l * 0.2)
        data.pop("call_ball")
        data.pop("call_pocket")
        parsed = self.parse(data, state)
        self.assertEqual(parsed.intent, "break")
        self.assertIsNone(parsed.action.call_ball)
        with self.assertRaisesRegex(ValueError, "break cannot call"):
            self.parse(shot(intent="break", cue_x=TABLE.w * 0.4, cue_y=TABLE.l * 0.2), state)
        with self.assertRaisesRegex(ValueError, "intent=break"):
            self.parse(data | {"intent": "pot"}, state)

    def test_explicit_safety_has_no_call(self):
        data = shot(intent="safety")
        data.pop("call_ball")
        data.pop("call_pocket")
        parsed = self.parse(data)
        self.assertEqual(parsed.intent, "safety")
        self.assertIsNone(parsed.action.call_ball)
        with self.assertRaisesRegex(ValueError, "safety cannot call"):
            self.parse(shot(intent="safety"))

    def test_rejects_missing_call_illegal_target_and_pocket(self):
        data = shot()
        data.pop("call_pocket")
        with self.assertRaisesRegex(ValueError, "A pot must call"):
            self.parse(data)
        with self.assertRaisesRegex(ValueError, "legal target"):
            self.parse(shot(call_ball="8"))
        with self.assertRaisesRegex(ValueError, "table pocket"):
            self.parse(shot(call_pocket="made_up"))

    def test_rejects_unknown_missing_duplicate_and_nonfinite_fields(self):
        with self.assertRaisesRegex(ValueError, "Unknown shot field.*side"):
            self.parse(shot(side=1))
        data = shot()
        data.pop("top_spin")
        with self.assertRaisesRegex(ValueError, "Missing physical field.*top_spin"):
            self.parse(data)
        with self.assertRaisesRegex(ValueError, "Duplicate shot field"):
            parse_shot('{"angle_deg":90,"angle_deg":91}', task())
        with self.assertRaisesRegex(ValueError, "Non-finite JSON number"):
            self.parse(shot(power=float("nan")))
        with self.assertRaisesRegex(ValueError, "finite number"):
            self.parse(shot(power=True))

    def test_final_complete_correction_is_used_with_strict_fields(self):
        first = shot(side=1)
        corrected = shot(angle_deg=101.5)
        reply = json.dumps(first) + "\nCorrection: use this shot.\n" + json.dumps(corrected)
        parsed = parse_shot(reply, task())
        self.assertAlmostEqual(parsed.action.angle_deg, 101.5)
        with self.assertRaisesRegex(ValueError, "Unknown shot field.*side"):
            parse_shot(json.dumps(corrected) + "\n" + json.dumps(first), task())

    def test_physical_bounds_and_cue_position_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.parse(shot(power=1.001))
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.parse(shot(elevation_deg=90.0))
        with self.assertRaisesRegex(ValueError, "contact offset"):
            self.parse(shot(side_spin=0.95, top_spin=0.95))
        with self.assertRaisesRegex(ValueError, "Illegal cue ball placement"):
            self.parse(shot(cue_x=0.0, cue_y=0.0), task(placement="anywhere"))


if __name__ == "__main__":
    unittest.main()
