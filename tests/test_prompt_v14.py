"""Offline checks for the opt-in position/defense prompt candidate."""

from __future__ import annotations

import copy
import json
import re
import unittest
from dataclasses import replace

from decision_v10.dataset import load_pilot_state, pilot_count
from decision_v10.harness import _play_v3, game_from_state
from league_v4.harness import observation as v4_observation
from physics_v3.schema import parse_shot
from prompt_v13.advisory import search
from prompt_v14 import observation
from prompt_v14.advisory import format_report, render_advice


class PositionDefensePromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state = load_pilot_state(1, "test")
        cls.report = search(cls.state)

    def test_useful_examples_precede_pots_and_show_reference_deltas(self) -> None:
        self.assertLessEqual(self.report.simulations, 32)
        lines = format_report(self.report).splitlines()
        labels = [line.split(" {", 1)[0] for line in lines if " {" in line]
        self.assertEqual(labels[:3], ["SIDE-SPIN POSITION", "SAFETY", "POT"])
        spin = next(line for line in lines if line.startswith("SIDE-SPIN POSITION "))
        safety = next(line for line in lines if line.startswith("SAFETY "))
        self.assertIn("identical zero-spin shot", spin)
        self.assertRegex(spin, r"delta \+0\.\d{3}")
        self.assertIn("unchanged table, immediate pass/no defense", safety)
        self.assertRegex(safety, r"delta -0\.\d{3}")
        self.assertNotIn("private_witness", "\n".join(lines))
        self.assertLess(len("\n".join(lines)), 2800)

    def test_printed_examples_are_valid_and_match_physical_replay(self) -> None:
        report = self.report
        checked = {json.dumps(item.shot, sort_keys=True): item
                   for item in (*report.spin, *report.safety, *report.pot)}
        lines = format_report(report).splitlines()
        for line in lines:
            match = re.search(r"\{[^{}]+\}", line)
            if match is None:
                continue
            raw = match.group()
            shot = json.loads(raw)
            parsed = parse_shot(raw, self.state)
            self.assertEqual(parsed.payload, shot)
            candidate = checked[json.dumps(shot, sort_keys=True)]
            game = game_from_state(self.state)
            event = _play_v3(game, raw)
            self.assertEqual(event["foul"], candidate.foul)
            self.assertEqual(event["called_pot"], candidate.called_pot)
            self.assertEqual(tuple(event["cue_final"]), candidate.cue_final)
        spin = next(item for item in report.spin
                    if item.spin_gain is not None and item.spin_gain > 0.01)
        baseline = next(item for item in report.pot
                        if item.shot == {**spin.shot, "side_spin": 0.0})
        self.assertAlmostEqual(spin.next_access - baseline.next_access,
                               spin.spin_gain, places=6)

    def test_unpaired_spin_is_not_presented(self) -> None:
        spin = next(item for item in self.report.spin
                    if item.spin_gain is not None and item.spin_gain > 0.01)
        missing_baseline = replace(self.report, pot=())
        self.assertNotIn("SIDE-SPIN POSITION {", format_report(missing_baseline))
        inconsistent = replace(self.report, spin=(replace(spin, spin_gain=0.9),))
        self.assertNotIn("SIDE-SPIN POSITION {", format_report(inconsistent))

    def test_public_state_only_full_controls_and_break_parity(self) -> None:
        public = {key: copy.deepcopy(self.state[key]) for key in
                  ("phase", "placement", "group", "balls")}
        poisoned = copy.deepcopy(self.state)
        poisoned.update(scenario="private_witness_label",
                        secret_best_shot={"angle_deg": 12345},
                        state_sha256="do-not-reveal")
        original = copy.deepcopy(poisoned)
        self.assertEqual(render_advice(public), render_advice(poisoned))
        self.assertEqual(poisoned, original)
        game = game_from_state(self.state)
        base = v4_observation(game, self.state["shot_index"])
        full = observation(game, self.state["shot_index"])
        self.assertTrue(full.startswith(base + "\nGuarded Pooltool public-table advice:"))
        self.assertIn("any legal angle, power, side/top spin, elevation, cue placement", full)
        self.assertEqual(observation(game, self.state["shot_index"],
                                     max_simulations=0), base)
        break_state = next(load_pilot_state(i, "test")
                           for i in range(pilot_count("test"))
                           if load_pilot_state(i, "test")["phase"] == "break")
        break_game = game_from_state(break_state)
        self.assertEqual(observation(break_game, break_state["shot_index"]),
                         v4_observation(break_game, break_state["shot_index"]))


if __name__ == "__main__":
    unittest.main()
