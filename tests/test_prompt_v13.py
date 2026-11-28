"""Physical and privacy checks for the opt-in search advisory."""

from __future__ import annotations

import copy
import json
import unittest

from decision_v10.dataset import load_pilot_state, pilot_count
from decision_v10.harness import _play_v3, game_from_state
from league_v4.harness import observation as v4_observation
from physics_v3.schema import parse_shot
from prompt_v13 import observation
from prompt_v13.advisory import render_advice, search


class SearchAdvisoryTests(unittest.TestCase):
    def test_uses_only_public_table_and_does_not_mutate_it(self) -> None:
        state = load_pilot_state(1, "test")
        original = copy.deepcopy(state)
        public = {key: copy.deepcopy(state[key]) for key in
                  ("phase", "placement", "group", "balls")}
        poisoned = copy.deepcopy(state)
        poisoned.update(scenario="private_witness_label",
                        secret_best_shot={"angle_deg": 12345},
                        state_sha256="do-not-reveal")
        self.assertEqual(search(public, max_simulations=8),
                         search(poisoned, max_simulations=8))
        self.assertEqual(state, original)
        self.assertEqual(poisoned["balls"], original["balls"])
        self.assertLessEqual(search(public, max_simulations=1).simulations, 1)

    def test_pot_safety_and_spin_examples_match_playable_physics(self) -> None:
        state = load_pilot_state(1, "test")
        report = search(state)
        self.assertLessEqual(report.simulations, 32)
        choices = [
            next(item for item in report.pot if not item.foul and item.called_pot),
            next(item for item in report.safety
                 if item.safety_gain is not None and item.safety_gain > 0.05),
            next(item for item in report.spin
                 if item.spin_gain is not None and item.spin_gain > 0.01),
        ]
        for candidate in choices:
            with self.subTest(kind=candidate.kind):
                parsed = parse_shot(json.dumps(candidate.shot), state)
                self.assertEqual(parsed.payload, candidate.shot)
                game = game_from_state(state)
                event = _play_v3(game, json.dumps(candidate.shot))
                self.assertEqual(event["foul"], candidate.foul)
                self.assertEqual(event["called_pot"], candidate.called_pot)
                self.assertEqual(event["first_hit"], candidate.first_hit)
                self.assertEqual(tuple(event["pocketed"]), candidate.pocketed)
                self.assertEqual(tuple(event["cue_final"]), candidate.cue_final)

    def test_observation_keeps_v4_rules_and_all_v3_controls(self) -> None:
        state = load_pilot_state(1, "test")
        game = game_from_state(state)
        base = v4_observation(game, state["shot_index"])
        full = observation(game, state["shot_index"])
        self.assertTrue(full.startswith(base + "\nGuarded Pooltool search advice:"))
        self.assertIn("SIDE-SPIN POSITION {", full)
        self.assertIn("SAFETY {", full)
        self.assertLess(len(full), 12_000)
        self.assertNotIn("private_witness", full)
        for field in ("angle_deg", "power", "side_spin", "top_spin",
                      "elevation_deg", "call_ball", "call_pocket"):
            self.assertIn(field, full)
        self.assertIn("any legal angle, power, spin, elevation, cue placement", full)
        self.assertEqual(observation(game, state["shot_index"], max_simulations=0),
                         base)

    def test_break_observation_is_byte_identical(self) -> None:
        state = next(load_pilot_state(index, "test")
                     for index in range(pilot_count("test"))
                     if load_pilot_state(index, "test")["phase"] == "break")
        game = game_from_state(state)
        self.assertEqual(observation(game, state["shot_index"]),
                         v4_observation(game, state["shot_index"]))
        self.assertEqual(render_advice(state), "")


if __name__ == "__main__":
    unittest.main()
