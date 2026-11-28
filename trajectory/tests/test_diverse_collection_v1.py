"""Physical replay and data-leakage gates for the offline native collector."""

from __future__ import annotations

import json
import math
import unittest
from collections import Counter

from diverse_collection_v1.dataset import (
    MANIFEST_PATH, WITNESS_PATH, count, geometry_hash, load_state,
    verify_exclusions,
)
from diverse_collection_v1.reward import IMPORT_THRESHOLD, grade_response
from diverse_collection_v1.spec import build_spec
from physics_v2.engine import TABLE, legal_targets
from physics_v3.schema import parse_shot


class DiverseCollectionReplayTests(unittest.TestCase):
    def test_frozen_balance_and_exclusions(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text())
        self.assertEqual(manifest["counts"], {
            "train": {"break": 12, "safety": 12, "position": 12},
            "test": {"break": 4, "safety": 4, "position": 4},
        })
        self.assertEqual((count("train"), count("test")), (36, 12))
        self.assertEqual(len(build_spec().tasks), 48)
        seen = set()
        seeds = {}
        for split in ("train", "test"):
            rows = [load_state(i, split) for i in range(count(split))]
            self.assertEqual(Counter(row["scenario"] for row in rows),
                             manifest["counts"][split])
            self.assertEqual([row["scenario"] for row in rows],
                             ["break", "safety", "position"] * (count(split) // 3))
            seeds[split] = {row["rack_seed"] for row in rows}
            for row in rows:
                geometry = geometry_hash(row)
                self.assertNotIn(geometry, seen)
                seen.add(geometry)
        self.assertFalse(seeds["train"] & seeds["test"])
        verify_exclusions()

    def test_full_playable_controls_and_real_break(self) -> None:
        state = load_state(0, "train")
        raw = json.dumps({
            "intent": "break", "angle_deg": 90, "power": .92,
            "side_spin": .20, "top_spin": .30, "elevation_deg": 7,
            "cue_x": TABLE.w / 2, "cue_y": TABLE.l * .19,
        })
        parsed = parse_shot(raw, state)
        self.assertAlmostEqual(parsed.action.side_spin, .20)
        self.assertAlmostEqual(parsed.action.top_spin, .30)
        self.assertAlmostEqual(parsed.action.elevation_deg, 7)
        self.assertAlmostEqual(parsed.action.cue_x, TABLE.w / 2)
        # A center-hit reference must physically execute and create a useful
        # legal spread. This checks the real Game.play transition and guard.
        reference = json.dumps({**json.loads(raw), "side_spin": 0,
                                "top_spin": 0, "elevation_deg": 0})
        grade = grade_response(reference, state)
        self.assertEqual(grade.kind, "useful_legal_break")
        self.assertFalse(grade.event["foul"])
        self.assertGreaterEqual(grade.reward, IMPORT_THRESHOLD)
        self.assertGreaterEqual(grade.metrics["spread_m"], .30)

    def test_private_safety_witness_replays_and_intent_is_not_reward(self) -> None:
        witnesses = [row for row in json.loads(WITNESS_PATH.read_text())
                     if row["scenario"] == "safety"]
        by_state = {load_state(i, split)["state_sha256"]: load_state(i, split)
                    for split in ("train", "test") for i in range(count(split))}
        self.assertEqual(len(witnesses), 16)
        for witness in witnesses:
            state = by_state[witness["state_sha256"]]
            grade = grade_response(json.dumps(witness["shot"]), state)
            self.assertEqual(grade.kind, "effective_legal_defense")
            self.assertGreaterEqual(grade.reward, IMPORT_THRESHOLD)
            self.assertTrue(grade.metrics["clean_turnover"])
            self.assertGreaterEqual(grade.metrics["opportunity_drop"], .15)
            self.assertLessEqual(grade.metrics["opponent_after"], .50)
        state = by_state[witnesses[0]["state_sha256"]]
        cue = next(ball for ball in state["balls"] if ball["id"] == "cue")
        target = next(ball for ball in state["balls"] if ball["id"] in legal_targets(state))
        aim = math.degrees(math.atan2(target["y"] - cue["y"],
                                      target["x"] - cue["x"])) % 360
        weak = json.dumps({"intent": "safety", "angle_deg": aim,
                           "power": 0, "side_spin": 0, "top_spin": 0,
                           "elevation_deg": 0})
        self.assertLess(grade_response(weak, state).reward, IMPORT_THRESHOLD)
        self.assertEqual(grade_response('{"intent":"safety"}', state).reward, 0)

    def test_position_witnesses_beat_identical_zero_side_spin(self) -> None:
        witnesses = [row for row in json.loads(WITNESS_PATH.read_text())
                     if row["scenario"] == "position"]
        by_state = {load_state(i, split)["state_sha256"]: load_state(i, split)
                    for split in ("train", "test") for i in range(count(split))}
        self.assertEqual(len(witnesses), 16)
        self.assertTrue(all(witness["shot"]["side_spin"] != 0 for witness in witnesses))
        for witness in witnesses:
            state = by_state[witness["state_sha256"]]
            shot = witness["shot"]
            grade = grade_response(json.dumps(shot), state)
            self.assertEqual(grade.kind, "effective_spin_position")
            self.assertGreaterEqual(grade.reward, IMPORT_THRESHOLD)
            self.assertTrue(grade.event["called_pot"])
            self.assertFalse(grade.event["foul"])
            self.assertTrue(grade.metrics["zero_spin_called_pot"])
            self.assertFalse(grade.metrics["zero_spin_foul"])
            self.assertGreaterEqual(grade.metrics["opportunity_gain"], .15)
            self.assertGreaterEqual(grade.metrics["cue_shift_m"], .05)
            self.assertGreaterEqual(witness["metrics"]["perturbation_passes"], 3)
            stable = 0
            for key, delta in (("angle_deg", -.1), ("angle_deg", .1),
                               ("side_spin", -.05), ("side_spin", .05)):
                variant = {**shot, key: shot[key] + delta}
                stable += (grade_response(json.dumps(variant), state).kind ==
                           "effective_spin_position")
            self.assertGreaterEqual(stable, 3)
            zero_grade = grade_response(json.dumps({**shot, "side_spin": 0}), state)
            self.assertLess(zero_grade.reward, IMPORT_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
