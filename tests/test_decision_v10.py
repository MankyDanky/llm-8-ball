"""Offline gates for the one-trainable-shot decision curriculum."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import (BREAK_SEED_BASE, load_state,
                                  split_count, state_fingerprint)
from decision_v10.harness import (evaluate_response, game_from_state, run,
                                  ContinuationLimitExceeded, FOLLOWUP_SHOT_CAP)
from decision_v10.packaging import stage_runtime
from decision_v10.opponent import GuardedSearchOpponent, guarded_score
from decision_v10.reward import score_decision
from decision_v10.spec import (PILOT_TEST_COUNT, PILOT_TRAIN_COUNT,
                               build_spec)
from physics_v3.schema import parse_shot


class DecisionDatasetTests(unittest.TestCase):
    def test_stratified_source_and_fresh_break_racks(self) -> None:
        self.assertEqual((split_count("train"), split_count("test")), (24_000, 1_200))
        scenarios = [load_state(i, "train")["scenario"] for i in range(15)]
        self.assertEqual(len(set(scenarios)), 15)
        self.assertEqual(Counter(load_state(i, "train")["scenario"]
                                 for i in range(PILOT_TRAIN_COUNT)),
                         Counter({scenario: 50 for scenario in scenarios}))
        self.assertEqual(Counter(load_state(i, "test")["scenario"]
                                 for i in range(PILOT_TEST_COUNT)),
                         Counter({scenario: 5 for scenario in scenarios}))
        train_break = load_state(14, "train")
        test_break = load_state(14, "test")
        self.assertEqual(train_break["rack_seed"], BREAK_SEED_BASE["train"] + 14)
        self.assertEqual(test_break["rack_seed"], BREAK_SEED_BASE["test"] + 14)
        self.assertNotEqual(state_fingerprint(train_break), state_fingerprint(test_break))
        self.assertEqual((train_break["phase"], train_break["placement"],
                          train_break["groups"]),
                         ("break", "behind_line", ["open", "open"]))
        self.assertEqual({ball["id"] for ball in train_break["balls"]},
                         {"cue"} | {str(i) for i in range(1, 16)})
        self.assertTrue(set(range(BREAK_SEED_BASE["train"],
                                  BREAK_SEED_BASE["train"] + PILOT_TRAIN_COUNT)).isdisjoint(
                         range(1_100_000_000, 1_500_000_100)))

    def test_bad_state_ids_rejected(self) -> None:
        for split, index in (("train", -1), ("test", 1200), ("invalid", 0)):
            with self.assertRaises(ValueError):
                load_state(index, split)


class DecisionRewardTests(unittest.TestCase):
    def test_losing_pot_scores_below_winning_safety(self) -> None:
        pot = {"foul": False, "called_pot": True, "pocketed": ["3"]}
        safe = {"foul": False, "called_pot": False, "pocketed": []}
        foul = {"foul": True, "called_pot": False, "pocketed": ["cue"]}
        losing_pot, _ = score_decision(outcome=0.0, first_event=pot,
                                       first_phase="regular", intent="pot")
        winning_safety, _ = score_decision(outcome=1.0, first_event=safe,
                                            first_phase="regular", intent="safety")
        foul_score, _ = score_decision(outcome=1.0, first_event=foul,
                                       first_phase="regular", intent="safety")
        self.assertEqual((losing_pot, winning_safety, foul_score),
                         (0.1, 0.925, 0.0))
        self.assertLess(losing_pot, winning_safety)

    def test_unchanged_full_control_first_shot_and_guarded_transition(self) -> None:
        state = load_state(14, "test")
        payload = {"intent": "break", "angle_deg": 89.5, "power": 0.84,
                   "side_spin": 0.14, "top_spin": -0.11, "elevation_deg": 2.0,
                   "cue_x": 0.48, "cue_y": 0.37}
        raw = json.dumps(payload)
        parsed = parse_shot(raw, state)
        self.assertEqual(parsed.action.side_spin, 0.14)
        self.assertEqual(parsed.action.top_spin, -0.11)
        self.assertEqual(parsed.action.elevation_deg, 2.0)
        direct = game_from_state(state)
        direct.play(json.dumps({key: value for key, value in parsed.payload.items()
                                if key != "intent"}), include_animation=False)
        with patch("decision_v10.harness.continue_game", return_value=(0, 0)):
            result = evaluate_response(raw, state)
        self.assertEqual(result.first_event, direct.last)
        self.assertEqual(result.first_event["action"]["side_spin"], 0.14)
        self.assertEqual(result.first_event["action"]["top_spin"], -0.11)
        self.assertEqual(result.first_event["action"]["elevation_deg"], 2.0)
        self.assertEqual(result.termination_reason, "ENV_DONE")

    def test_followup_cap_is_visible_harness_error(self) -> None:
        state = load_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        with self.assertRaises(ContinuationLimitExceeded):
            evaluate_response(raw, state, max_followup_shots=0)

    def test_simulation_error_is_not_mislabeled_invalid_action(self) -> None:
        state = load_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        with patch("decision_v10.harness.Game.play", side_effect=ValueError("physics fault")):
            with self.assertRaisesRegex(ValueError, "physics fault"):
                evaluate_response(raw, state)

    def test_invalid_actor_action_is_scored_zero(self) -> None:
        state = load_state(0, "test")
        result = evaluate_response('{"intent":"pot","angle_deg":90}', state)
        self.assertEqual((result.termination_reason, result.reward,
                          result.schema_valid, result.followup_shots),
                         ("ENV_DONE", 0.0, False, 0))

    def test_actual_continuation_finishes_from_reachable_state(self) -> None:
        state = load_state(0, "test")
        actor = GuardedSearchOpponent(8)
        raw = actor(state, "")
        result = evaluate_response(raw, state, policy=actor)
        self.assertTrue(result.schema_valid)
        self.assertEqual(result.termination_reason, "ENV_DONE")
        self.assertIn(result.continuation_outcome, (0.0, 1.0))
        self.assertLess(result.followup_shots, FOLLOWUP_SHOT_CAP)
        self.assertEqual(result.reward_details["continuation_outcome"],
                         result.continuation_outcome)

    def test_fixed_search_skips_pooltool_runaway_and_finishes(self) -> None:
        state = load_state(42, "test")  # hard_no_clear
        policy = GuardedSearchOpponent(8)
        shot = json.loads(policy(state, ""))
        shot["power"] -= 0.2
        result = evaluate_response(json.dumps(shot), state, policy=policy)
        self.assertEqual(result.termination_reason, "ENV_DONE")
        self.assertEqual(result.first_event["foul"], True)
        self.assertEqual(result.followup_shots, 3)
        self.assertIsNotNone(result.winner)

    def test_managed_entrypoint_makes_exactly_one_policy_call(self) -> None:
        state = load_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        calls = []
        rewards = []
        completions = []

        class FakeCompletions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=raw))])

        class FakeTrajectories:
            def create(self):
                return SimpleNamespace(tid="local-test")

            def log_reward(self, *args, **kwargs):
                rewards.append((args, kwargs))

            def complete(self, *args, **kwargs):
                completions.append((args, kwargs))

        fake = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions()),
            trajectories=FakeTrajectories(),
        )
        with patch("decision_v10.harness.Client", return_value=fake):
            run(0, "test")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "policy")
        self.assertEqual(len(rewards), 1)
        self.assertEqual(completions, [(('local-test',),
                                        {'termination_reason': 'ENV_DONE'})])

    def test_managed_continuation_cap_records_error(self) -> None:
        state = load_state(0, "test")
        raw = GuardedSearchOpponent(8)(state, "")
        completed = []
        fake = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_:
                SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=raw))]))),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="local-cap"),
                log_reward=lambda *_args, **_kwargs: self.fail("Capped task was graded"),
                complete=lambda *_args, **kwargs: completed.append(kwargs["termination_reason"]),
            ),
        )
        with patch("decision_v10.harness.Client", return_value=fake), \
             patch("decision_v10.harness.continue_game", return_value=(None, 40)):
            with self.assertRaises(ContinuationLimitExceeded):
                run(0, "test")
        self.assertEqual(completed, ["ERROR"])


class DecisionPackagingTests(unittest.TestCase):
    def test_bounded_manifest_and_staged_guard(self) -> None:
        self.assertEqual(guarded_score.__module__, "physics_v8.guard")
        spec = build_spec()
        self.assertEqual(len(spec.tasks), PILOT_TRAIN_COUNT + PILOT_TEST_COUNT)
        self.assertEqual(len({task.name for task in spec.tasks}), len(spec.tasks))
        with self.assertRaises(ValueError):
            build_spec(train_count=751)
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertTrue((root / "physics_v6" / "tasks.jsonl").is_file())
            self.assertTrue((root / "play" / "rack.py").is_file())
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            process = subprocess.run(
                [sys.executable, "-c",
                 "from decision_v10.dataset import load_state; "
                 "from decision_v10.harness import evaluate_response; "
                 "from decision_v10.opponent import GuardedSearchOpponent; "
                 "from physics_v2.engine import simulate; "
                 "import json; policy=GuardedSearchOpponent(8); "
                 "state=load_state(42, 'test'); "
                 "shot=json.loads(policy(state, '')); shot['power']-=0.2; "
                 "result=evaluate_response(json.dumps(shot), state, policy=policy); "
                 "assert result.termination_reason=='ENV_DONE'; "
                 "assert result.followup_shots==3; "
                 "print(load_state(14, 'train')['scenario'], "
                 "simulate.__module__, result.termination_reason)"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(process.stdout.strip(),
                             "break physics_v8.guard ENV_DONE")


if __name__ == "__main__":
    unittest.main()
