"""Controlled v9 angle-format A/B on the exact guarded v8 game contract."""

from __future__ import annotations

import json
import tempfile
import unittest

from league_v4.harness import play_episode as play_v4_episode
from relative_aim_gate.harness import play_episode
from relative_aim_gate.packaging import runtime_digest, stage_runtime
from relative_aim_gate.spec import SPEC_NAMES, TEST_GAMES, build_spec
from physics_v3.prompt import SYSTEM_PROMPT


SAFE_SHOT = json.dumps({
    "intent": "safety", "angle_deg": 90.0, "power": 0.5,
    "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
})


def safe_policy(_task, _prompt):
    return SAFE_SHOT


class V9PairedGateTests(unittest.TestCase):
    def test_both_specs_have_identical_openings_seats_and_runtime_contract(self):
        control = build_spec("control", "dpy_example")
        relative = build_spec("relative", "dpy_example")
        self.assertEqual(control.name, SPEC_NAMES["control"])
        self.assertEqual(relative.name, SPEC_NAMES["relative"])
        self.assertEqual(len(control.tasks), TEST_GAMES)
        self.assertEqual(len(relative.tasks), TEST_GAMES)
        for index, (left, right) in enumerate(zip(control.tasks, relative.tasks)):
            self.assertEqual(left.name, right.name)
            self.assertEqual(left.split, right.split)
            self.assertEqual(left.env_vars, right.env_vars)
            self.assertEqual(left.run_command.replace("--variant control",
                                                      "--variant relative"),
                             right.run_command)
            self.assertIn(f"--episode-id {index} ", left.run_command)
        self.assertEqual(SYSTEM_PROMPT, __import__("state_action_v9.prompt",
                                                  fromlist=["SYSTEM_PROMPT"]).SYSTEM_PROMPT)

    def test_absolute_shots_are_identical_to_v4_for_both_actor_seats(self):
        for episode_id in (0, 1):
            with self.subTest(episode_id=episode_id):
                baseline = play_v4_episode(episode_id, "test", safe_policy,
                                           safe_policy, max_shots=2)
                control, control_relative = play_episode(
                    episode_id, safe_policy, safe_policy,
                    variant="control", max_shots=2)
                candidate, candidate_relative = play_episode(
                    episode_id, safe_policy, safe_policy,
                    variant="relative", max_shots=2)
                self.assertEqual(control, baseline)
                self.assertEqual(candidate, baseline)
                self.assertEqual((control_relative, candidate_relative), (0, 0))

    def test_stage_contains_guard_and_one_shared_candidate_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = stage_runtime(folder)
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertTrue((root / "physics_v2" / "_v8_original_engine.py").is_file())
            self.assertTrue((root / "state_action_v9" / "schema.py").is_file())
            self.assertTrue((root / "relative_aim_gate" / "harness.py").is_file())
            self.assertEqual(len(runtime_digest(root)), 64)


if __name__ == "__main__":
    unittest.main()
