"""A scratch must leave a valid cue position even when preferred spots are busy."""

import unittest

from physics_v2.engine import TABLE, valid_cue_position
from play.server import free_cue_position


class CuePlacementTest(unittest.TestCase):
    def test_falls_back_when_all_preferred_positions_are_occupied(self):
        positions = [
            (TABLE.w * x, TABLE.l * y)
            for y in (0.25, 0.35, 0.5, 0.65)
            for x in (0.5, 0.25, 0.75)
        ]
        balls = [
            {"id": str(index), "x": x, "y": y}
            for index, (x, y) in enumerate(positions, start=1)
        ]
        x, y = free_cue_position(balls)
        self.assertTrue(valid_cue_position(
            {"placement": "anywhere", "balls": balls}, x, y,
        ))
        self.assertNotIn((x, y), positions)


if __name__ == "__main__":
    unittest.main()
