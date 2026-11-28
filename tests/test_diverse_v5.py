"""Material data, physics and packaging invariants for the v5 curriculum."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from diverse_collection_v5.packaging import stage_runtime
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5.selection import (RARE_SCENARIOS, V6_SCENARIOS,
                                             make_selection, selected_state,
                                             selection, source_references)
from diverse_collection_v5.spec import build_spec
from physics_v3.schema import parse_shot


ROOT = Path(__file__).resolve().parents[1]


class DiverseV5Tests(unittest.TestCase):
    def test_pinned_data_and_split_separation(self):
        selected = selection()
        self.assertEqual(make_selection(), selected)
        train_v6 = [ref for ref in selected["train"] if ref["source"] == "v6"]
        self.assertEqual(Counter(ref["scenario"] for ref in train_v6),
                         {scenario: 400 for scenario in V6_SCENARIOS})
        rare = [ref for ref in selected["train"] if ref["source"] == "v1" and
                ref["scenario"] in RARE_SCENARIOS]
        self.assertEqual(Counter(ref["scenario"] for ref in rare),
                         {"safety": 12, "position": 12})
        self.assertEqual(selected["audit"]["cross_split_state_overlap"], 0)
        self.assertEqual(selected["audit"]["cross_split_geometry_overlap"], 0)
        self.assertEqual(selected["audit"]["cross_split_rack_overlap"], 0)

    def test_screen_and_full_manifests_have_stable_unique_task_names(self):
        screen = build_spec(train_per_scenario=2, test_per_scenario=2,
                            rare_train_repeats=1)
        full = build_spec()
        self.assertNotEqual(screen.name, full.name)
        self.assertEqual(Counter(task.split for task in screen.tasks),
                         {"train": 66, "test": 42})
        self.assertEqual(Counter(task.split for task in full.tasks),
                         {"train": 6204, "test": 312})
        self.assertEqual(len({task.name for task in full.tasks}), len(full.tasks))
        self.assertTrue({task.name for task in screen.tasks} <=
                        {task.name for task in full.tasks})

    def test_full_control_ball_in_hand_and_actual_foul_zero(self):
        ref = next(ref for ref in source_references("train")
                   if ref["source"] == "v6" and ref["scenario"] == "bih_open")
        state = selected_state("v6", ref["source_task_id"], "train")
        cue = next(ball for ball in state["balls"] if ball["id"] == "cue")
        shot = {"intent": "safety", "angle_deg": 37.25, "power": .45,
                "side_spin": .3, "top_spin": -.2, "elevation_deg": 12.0,
                "cue_x": cue["x"], "cue_y": cue["y"]}
        parsed = parse_shot(json.dumps(shot), state)
        self.assertEqual(parsed.payload["side_spin"], .3)
        self.assertEqual(parsed.payload["top_spin"], -.2)
        self.assertEqual(parsed.payload["elevation_deg"], 12.0)
        with self.assertRaises(ValueError):
            parse_shot(json.dumps({k: v for k, v in shot.items()
                                   if k not in {"cue_x", "cue_y"}}), state)

        safety = selected_state("v1", 1, "train")
        weak = {"intent": "safety", "angle_deg": 0, "power": 0,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0}
        result = grade_response(json.dumps(weak), safety,
                                search_simulations=1, followup_cap=1)
        self.assertEqual(result.kind, "first_shot_foul")
        self.assertTrue(result.first_event["foul"])
        self.assertEqual(result.reward, 0)

    def test_clean_shot_continuation_cap_is_ungraded_error(self):
        witness = next(row for row in json.loads(
            (ROOT / "diverse_collection_v1" / "selection_witnesses.json").read_text())
            if row["split"] == "train" and row["scenario"] == "safety")
        source_id = next(source_id for source_id in range(36)
                         if selected_state("v1", source_id, "train")["state_sha256"] ==
                         witness["state_sha256"])
        state = selected_state("v1", source_id, "train")
        with self.assertRaisesRegex(RuntimeError, "exceeded 0 follow-up shots"):
            grade_response(json.dumps(witness["shot"]), state,
                           search_simulations=1, followup_cap=0)

    def test_physical_side_spin_gain_is_recorded(self):
        witness = next(row for row in json.loads(
            (ROOT / "diverse_collection_v1" / "selection_witnesses.json").read_text())
            if row["split"] == "train" and row["scenario"] == "position")
        source_id = next(source_id for source_id in range(36)
                         if selected_state("v1", source_id, "train")["state_sha256"] ==
                         witness["state_sha256"])
        state = selected_state("v1", source_id, "train")
        result = grade_response(json.dumps(witness["shot"]), state)
        self.assertEqual(result.tactical_kind, "retained_called_pot")
        self.assertTrue(result.tactical_metrics["zero_spin_called_pot"])
        self.assertGreater(result.tactical_metrics["positive_spin_gain"], 0)

    def test_staged_runtime_has_no_private_witness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "diverse_collection_v5" / "selection.json").is_file())
            self.assertTrue((root / "physics_v6" / "tasks.index.json").is_file())
            self.assertFalse(list(root.rglob("selection_witnesses.json")))


if __name__ == "__main__":
    unittest.main()
