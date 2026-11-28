"""Opt-in open-table hint coverage without changing playable observations."""

from __future__ import annotations

import unittest

from decision_v10.dataset import load_pilot_state, pilot_count
from decision_v10.harness import game_from_state
from league_v4.harness import observation as current_observation
from physics_v2.engine import TABLE, legal_targets
from physics_v3.planner import build_hints
from physics_v3.prompt import render_prompt as current_shot_prompt
from prompt_v12.coverage import observation, render_prompt, select_hints


class CoveragePromptTests(unittest.TestCase):
    @staticmethod
    def open_states():
        return [state for index in range(pilot_count("train"))
                if (state := load_pilot_state(index, "train"))["phase"] == "regular"
                and state["group"] == "open"]

    def test_open_table_covers_each_legal_ball_before_filling_by_rank(self) -> None:
        states = self.open_states()
        self.assertEqual(len(states), 100)
        for state in states:
            with self.subTest(task_id=state["id"], scenario=state["scenario"]):
                targets = legal_targets(state)
                ranked = build_hints(state, limit=len(TABLE.pockets) * len(targets))
                hints = select_hints(state)
                self.assertEqual(len(hints), min(len(ranked), max(12, len(targets))))
                self.assertEqual({hint["ball"] for hint in hints}, targets)
                covered = hints[:len(targets)]
                self.assertEqual(len({hint["ball"] for hint in covered}), len(targets))
                self.assertEqual(
                    covered,
                    [next(hint for hint in ranked if hint["ball"] == ball)
                     for ball in dict.fromkeys(hint["ball"] for hint in ranked)],
                )
                selected = {(hint["ball"], hint["pocket"]) for hint in covered}
                self.assertEqual(hints[len(targets):],
                                 [hint for hint in ranked
                                  if (hint["ball"], hint["pocket"]) not in selected]
                                 [:len(hints) - len(targets)])

    def test_open_prompt_preserves_full_shot_contract_and_is_bounded(self) -> None:
        for state in self.open_states():
            with self.subTest(task_id=state["id"]):
                current = current_shot_prompt(state)
                variant = render_prompt(state)
                fixed_prefix = current_shot_prompt(state, hint_limit=0)
                self.assertTrue(variant.startswith(fixed_prefix + "\n"))
                self.assertLessEqual(len(variant), 6000)
                self.assertLessEqual(len(variant) - len(current), 500)
                for field in ("angle_deg", "power", "side_spin", "top_spin",
                              "elevation_deg", "call_ball", "call_pocket"):
                    self.assertIn(field, variant)
                if state["placement"] != "none":
                    self.assertIn("cue_x", variant)
                    self.assertIn("cue_y", variant)
                game = game_from_state(state)
                old_observation = current_observation(game, state["shot_index"])
                new_observation = observation(game, state["shot_index"])
                self.assertEqual(new_observation,
                                 old_observation[:-len(current)] + variant)

    def test_assigned_group_and_break_observations_are_byte_identical(self) -> None:
        checked = 0
        for index in range(pilot_count("test")):
            state = load_pilot_state(index, "test")
            if state["group"] == "open" and state["phase"] != "break":
                continue
            game = game_from_state(state)
            self.assertEqual(render_prompt(state), current_shot_prompt(state))
            self.assertEqual(observation(game, state["shot_index"]),
                             current_observation(game, state["shot_index"]))
            checked += 1
        self.assertEqual(checked, 65)

    def test_zero_hint_budget_matches_current_no_hint_prompt(self) -> None:
        state = self.open_states()[0]
        self.assertEqual(select_hints(state, hint_limit=0), [])
        self.assertEqual(render_prompt(state, hint_limit=0),
                         current_shot_prompt(state, hint_limit=0))
        game = game_from_state(state)
        old_tail = current_shot_prompt(state)
        old_observation = current_observation(game, state["shot_index"])
        self.assertEqual(observation(game, state["shot_index"], hint_limit=0),
                         old_observation[:-len(old_tail)] +
                         current_shot_prompt(state, hint_limit=0))


if __name__ == "__main__":
    unittest.main()
