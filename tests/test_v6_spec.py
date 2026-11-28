"""The v6 Trajectory manifest keeps the shot task surface complete."""

import unittest

from physics_v6.spec import TEST_COUNT, TRAIN_COUNT, task_spec
from physics_v3.schema import parse_shot as v3_parse_shot
from physics_v3.prompt import render_prompt as v3_render_prompt
from physics_v6.harness import parse_shot as v6_parse_shot
from physics_v6.harness import render_prompt as v6_render_prompt


class V6SpecTests(unittest.TestCase):
    def test_spec_counts_and_task_commands(self):
        self.assertEqual(TRAIN_COUNT, 24_000)
        self.assertEqual(TEST_COUNT, 1_200)
        first = task_spec(0, "train")
        last = task_spec(1199, "test")
        self.assertIn("physics_v6.harness", first.run_command)
        self.assertIn("--split test", last.run_command)
        with self.assertRaises(ValueError):
            task_spec(24_000, "train")
        with self.assertRaises(ValueError):
            task_spec(1_200, "test")

    def test_full_control_parser_and_prompt_are_unchanged(self):
        self.assertIs(v6_parse_shot, v3_parse_shot)
        self.assertIs(v6_render_prompt, v3_render_prompt)


if __name__ == "__main__":
    unittest.main()
