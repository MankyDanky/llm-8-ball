"""Offline contract checks for the predeclared seeded v5 mini-screen."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from decision_v10.harness import game_from_state
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.selection import selection
from diverse_collection_v5_seeded.packaging import stage_runtime
from diverse_collection_v5_seeded.prompt import (CUES, FULL_CONTROL, observation,
                                                 presentation_seed,
                                                 public_state_sha256)
from diverse_collection_v5_seeded.spec import PINNED, build_spec, pinned_state
from diverse_collection_v5_seeded_screen import (EVAL_OPTIONS, MIN_PROTECTED_RECONCILED,
                                                 MIN_PROTECTED_UNSETTLED,
                                                 PRIOR_V5_SCREEN_UNSETTLED_HOLD,
                                                 SAMPLE_ROLLOUTS, SCREEN, budget_guard,
                                                 replay_native, signal_summary)
from league_v4.harness import observation as v4_observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from prompt_v13.advisory import search
from prompt_v14.advisory import format_report


class SeededV5ScreenTests(unittest.TestCase):
    def test_pinned_eight_really_are_collapsed_v5_screen_tables(self):
        report_path = Path(__file__).resolve().parents[1] / "diverse_v5_native_sample_report.json"
        self.assertEqual(hashlib.sha256(report_path.read_bytes()).hexdigest(),
                         "12e0bd5b0d36f123b4d9abe3ba5faf2e90dc3635c6608129edf50c2d37c32f42")
        rows = json.loads(report_path.read_text())["rows"]
        for split, source, source_id, scenario, expected_fouls in PINNED:
            sample = [row for row in rows if
                      (row["split"], row["source"], row["source_task_id"]) ==
                      (split, source, source_id)]
            self.assertEqual(len(sample), 4)
            self.assertTrue(all(row["scenario"] == scenario and row["schema_valid"]
                                for row in sample))
            self.assertEqual(len({json.dumps(row["action"], sort_keys=True)
                                  for row in sample}), 1)
            self.assertEqual(sum(row["first_shot_foul"] for row in sample),
                             expected_fouls)

    def test_frozen_tasks_preserve_source_split_and_full_v3_protocol(self):
        self.assertEqual(len(SCREEN.tasks), 32)
        self.assertEqual(SAMPLE_ROLLOUTS, 32)
        self.assertEqual(EVAL_OPTIONS["val_trajectories_per_task"], 1)
        self.assertEqual(len({task.name for task in SCREEN.tasks}), 32)
        self.assertEqual({task.split for task in SCREEN.tasks}, {"train", "test"})
        self.assertTrue(all("full-control-v3" in task.tags for task in SCREEN.tasks))
        self.assertEqual(build_spec().name, SCREEN.name)
        self.assertEqual(len(PINNED), 8)
        self.assertEqual(sum(row[4] for row in PINNED), 4)
        selected = selection()
        self.assertEqual(selected["audit"]["cross_split_state_overlap"], 0)
        self.assertEqual(selected["audit"]["cross_split_geometry_overlap"], 0)
        self.assertEqual(selected["audit"]["cross_split_rack_overlap"], 0)
        train = {row["state_sha256"] for row in selected["train"]}
        test = {row["state_sha256"] for row in selected["test"]}
        self.assertFalse(train & test)

    def test_seed_only_uses_public_state_and_repeat(self):
        state = pinned_state("train", "v6", 5205)
        game = game_from_state(state)
        state_sha = public_state_sha256(game)
        self.assertEqual(state_sha, state["state_sha256"])
        seeds = [presentation_seed(state_sha, i) for i in range(4)]
        self.assertEqual(len(set(seeds)), 4)
        first = observation(game, state["shot_index"], 0)
        self.assertEqual(first, observation(game, state["shot_index"], 0))
        game.scenario = "private-train-label"
        game.split = "test"
        game.reward_witness = {"angle_deg": 9999}
        game.future_result = "secret"
        self.assertEqual(first, observation(game, state["shot_index"], 0))
        self.assertNotIn("private-train-label", first)
        self.assertNotIn("secret", first)
        self.assertNotIn("9999", first)
        with self.assertRaises(ValueError):
            presentation_seed(state_sha, 4)

    def test_seed_rotates_only_checked_examples_and_optional_cue(self):
        state = pinned_state("train", "v6", 5205)
        game = game_from_state(state)
        base = v4_observation(game, state["shot_index"])
        original = format_report(search(game.task())).splitlines()
        checked_examples = set(original[1:-1])
        messages = [observation(game, state["shot_index"], i) for i in range(4)]
        self.assertEqual(len(set(messages)), 4)
        self.assertEqual(len(CUES), 4)
        for i, message in enumerate(messages):
            self.assertTrue(message.startswith(base + "\n"))
            self.assertIn(presentation_seed(state["state_sha256"], i), message)
            lines = message.splitlines()
            self.assertEqual(lines[-1], FULL_CONTROL)
            cues = [cue for cue in CUES if cue in lines]
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0], CUES[int(presentation_seed(
                state["state_sha256"], i)[0], 16)])
            self.assertEqual(set(lines[lines.index(original[0]) + 1:
                                       lines.index(original[-1])]), checked_examples)
        self.assertEqual({next(cue for cue in CUES if cue in message)
                          for message in messages}, set(CUES))

    def test_break_has_same_base_facts_and_all_four_optional_cues(self):
        state = pinned_state("test", "v6", 14)
        game = game_from_state(state)
        base = v4_observation(game, state["shot_index"])
        messages = [observation(game, state["shot_index"], i) for i in range(4)]
        self.assertTrue(all(message.startswith(base + "\n") for message in messages))
        self.assertTrue(all("Guarded Pooltool public-table advice:" not in message
                            for message in messages))
        self.assertEqual({next(cue for cue in CUES if cue in message)
                          for message in messages}, set(CUES))

    def test_full_shot_parser_still_accepts_spin_elevation_placement_call_safety(self):
        state = pinned_state("train", "v6", 8350)
        pot = {"intent": "pot", "angle_deg": 202.42, "power": .14,
               "side_spin": .3, "top_spin": -.2, "elevation_deg": 12.0,
               "cue_x": .5774, "cue_y": .2209,
               "call_ball": "5", "call_pocket": "lb"}
        parsed = parse_shot(json.dumps(pot), state)
        self.assertEqual(parsed.payload["side_spin"], .3)
        self.assertEqual(parsed.payload["top_spin"], -.2)
        self.assertEqual(parsed.payload["elevation_deg"], 12.0)
        self.assertEqual(parsed.payload["call_ball"], "5")
        safety = {key: value for key, value in pot.items()
                  if key not in {"call_ball", "call_pocket"}}
        safety["intent"] = "safety"
        self.assertEqual(parse_shot(json.dumps(safety), state).intent, "safety")
        self.assertIn("ball/pocket call, or safety intent", FULL_CONTROL)

    def test_strict_native_replay_matches_v5_physical_grade(self):
        state = pinned_state("train", "v6", 5205)
        game = game_from_state(state)
        raw = json.dumps({"angle_deg": 113.82, "call_ball": "7",
                          "call_pocket": "lt", "elevation_deg": 0.0,
                          "intent": "pot", "power": .11,
                          "side_spin": 0.0, "top_spin": .1})
        grade = grade_response(raw, state)
        self.assertTrue(grade.schema_valid)
        self.assertAlmostEqual(grade.reward, .058103, places=6)
        from diverse_collection_v5_seeded.harness import REWARD_NAME
        expected = {"source": "v6", "source_task_id": 5205,
                    "split": "train", "repeat_index": 0,
                    "scenario": state["scenario"],
                    "state_sha256": state["state_sha256"],
                    "presentation_seed": presentation_seed(state["state_sha256"], 0),
                    **grade.summary()}
        messages = [SimpleNamespace(role="system", content=SYSTEM_PROMPT),
                    SimpleNamespace(role="user", content=observation(
                        game, state["shot_index"], 0)),
                    SimpleNamespace(role="assistant", content=raw)]
        item = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                               reward=grade.reward, trajectory_id="fake-native-1")
        detail = SimpleNamespace(trajectory_id="fake-native-1",
                                 steps=[SimpleNamespace(messages=messages, has_error=False)],
                                 reward_components=[SimpleNamespace(
                                     name=REWARD_NAME, value=grade.reward,
                                     explanation=json.dumps(expected))])
        row = replay_native(item, detail, ("train", "v6", 5205, 0))
        self.assertEqual(row["reward"], grade.reward)
        self.assertEqual(row["winner"], grade.winner)
        self.assertEqual(row["action"], parse_shot(raw, state).payload)
        altered = copy.deepcopy(detail)
        altered.steps[0].messages[1].content += " forced action"
        with self.assertRaises(RuntimeError):
            replay_native(item, altered, ("train", "v6", 5205, 0))
        altered = copy.deepcopy(detail)
        altered.reward_components[0].explanation = json.dumps({**expected, "reward": 1.0})
        with self.assertRaises(RuntimeError):
            replay_native(item, altered, ("train", "v6", 5205, 0))

    def test_native_harness_publishes_physical_reward_before_env_done(self):
        from diverse_collection_v5_seeded.harness import REWARD_NAME, run
        raw = json.dumps({"angle_deg": 113.82, "call_ball": "7",
                          "call_pocket": "lt", "elevation_deg": 0.0,
                          "intent": "pot", "power": .11,
                          "side_spin": 0.0, "top_spin": .1})
        fake = MagicMock()
        fake.trajectories.create.return_value.tid = "fake-harness-1"
        fake.chat.completions.create.return_value.choices = [SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=raw))]
        with patch("diverse_collection_v5_seeded.harness.Client", return_value=fake):
            run("v6", 5205, "train", repeat_index=0)
        fake.trajectories.log_reward.assert_called_once()
        fake.trajectories.complete.assert_called_once_with(
            "fake-harness-1", termination_reason="ENV_DONE")
        reward_call = fake.trajectories.log_reward.call_args
        self.assertEqual(reward_call.kwargs["name"], REWARD_NAME)
        expected = grade_response(raw, pinned_state("train", "v6", 5205))
        self.assertEqual(reward_call.kwargs["value"], expected.reward)
        self.assertEqual(json.loads(reward_call.kwargs["explanation"])["presentation_seed"],
                         presentation_seed(pinned_state("train", "v6", 5205)[
                             "state_sha256"], 0))
        names = [call[0] for call in fake.trajectories.mock_calls]
        self.assertLess(names.index("log_reward"), names.index("complete"))
        truncated = MagicMock()
        truncated.trajectories.create.return_value.tid = "fake-harness-2"
        truncated.chat.completions.create.return_value.choices = [SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content=raw))]
        with patch("diverse_collection_v5_seeded.harness.Client", return_value=truncated):
            run("v6", 5205, "train", repeat_index=0)
        truncated.trajectories.log_reward.assert_not_called()
        truncated.trajectories.complete.assert_called_once_with(
            "fake-harness-2", termination_reason="TRUNCATION")

    def test_frozen_signal_gates_reject_flat_and_accept_synthetic_signal(self):
        rows = []
        for table_index, (split, source, source_id, scenario, _) in enumerate(PINNED):
            state = pinned_state(split, source, source_id)
            for repeat_index in range(4):
                rows.append({"trajectory_id": f"fake-{table_index}-{repeat_index}",
                             "split": split, "source": source,
                             "source_task_id": source_id,
                             "repeat_index": repeat_index, "scenario": scenario,
                             "state_sha256": state["state_sha256"],
                             "presentation_seed": presentation_seed(
                                 state["state_sha256"], repeat_index),
                             "schema_valid": True, "first_shot_foul": False,
                             "action": {"angle_deg": 90.0}, "reward": .1,
                             "winner": state["turn"]})
        flat = signal_summary(rows)
        self.assertFalse(flat["passes"])
        self.assertTrue(flat["gates"]["all_32_native_env_done_and_physically_replayed"])
        for table_index in range(4):
            row = rows[table_index * 4 + 1]
            row["action"] = {"angle_deg": 91.0}
        for table_index in (0, 1):
            row = rows[table_index * 4 + 1]
            row["reward"] = .13
            row["winner"] = 1 - pinned_state(*PINNED[table_index][:3])["turn"]
        self.assertTrue(signal_summary(rows)["passes"])
        rows[0]["presentation_seed"] = "wrong"
        with self.assertRaises(RuntimeError):
            signal_summary(rows)

    def test_staging_excludes_private_witness_and_wallet_gate_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = stage_runtime(folder)
            self.assertTrue((root / "diverse_collection_v5_seeded" / "prompt.py").is_file())
            self.assertFalse(list(Path(root).rglob("selection_witnesses.json")))
        with self.assertRaises(RuntimeError):
            budget_guard(None, None, None)
        now = datetime.now(timezone.utc).isoformat()
        self.assertEqual(PRIOR_V5_SCREEN_UNSETTLED_HOLD, Decimal("2"))
        self.assertEqual(MIN_PROTECTED_UNSETTLED, Decimal("577.3128"))
        self.assertEqual(MIN_PROTECTED_RECONCILED, Decimal("509.3128"))
        with self.assertRaises(RuntimeError):
            budget_guard("542.04", now, "0")
        with self.assertRaises(RuntimeError):
            budget_guard("542.04", now, "507.3128")
        with self.assertRaises(RuntimeError):
            budget_guard("520", now, "0",
                         first_gate_posted_bill=Decimal("17.37907528"))
        with self.assertRaises(RuntimeError):
            budget_guard("520", now, "507.3128",
                         first_gate_posted_bill=Decimal("17.37907528"))
        allowed = budget_guard("520", now, "509.3128",
                               first_gate_posted_bill=Decimal("17.37907528"))
        self.assertEqual(allowed["minimum_protected_credits"], "509.3128")
        self.assertEqual(allowed["prior_v5_screen_unsettled_hold_credits"], "2")
        with self.assertRaises(RuntimeError):
            budget_guard("542.04", now, "509.3128",
                         first_gate_posted_bill=Decimal("17.37907528"))


if __name__ == "__main__":
    unittest.main()
