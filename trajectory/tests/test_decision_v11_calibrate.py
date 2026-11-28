"""Offline identity checks for fixed-cohort action-diversity calibration."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace as Obj

import decision_v11_calibrate as calibrate
from decision_v10.dataset import load_pilot_state
from decision_v11.spec import task_spec
from physics_v2.engine import legal_targets


class CalibrationPlanTests(unittest.TestCase):
    def test_exact_test_cohort_and_original_runtime(self) -> None:
        spec = calibrate.build_calibration_spec()
        self.assertEqual(spec.name, calibrate.SPEC_NAME)
        for split in ("train", "test"):
            tasks = [task for task in spec.tasks if task.split == split]
            self.assertEqual(len(tasks), calibrate.TASKS)
            self.assertEqual([task.run_command for task in tasks],
                             [task_spec(index, split).run_command
                              for index in range(calibrate.TASKS)])
        scenarios = [load_pilot_state(index, "test")["scenario"]
                     for index in range(calibrate.TASKS)]
        self.assertEqual(len(set(scenarios)), calibrate.TASKS)
        self.assertEqual(calibrate._staged_digest(), calibrate.RUNTIME_DIGEST)

    def test_calibration_uses_all_tasks_eight_times(self) -> None:
        for temperature in calibrate.TEMPERATURES:
            options = calibrate.options(temperature)
            self.assertEqual(options["val_num_tasks"], calibrate.TASKS)
            self.assertEqual(options["val_trajectories_per_task"], calibrate.REPEATS)
            self.assertEqual(options["temperature"], temperature)
            self.assertEqual(options["reasoning_effort"], "off")

    def test_remote_map_rejects_random_subset(self) -> None:
        tasks = [Obj(task_id=f"bmt_{index}", split="test",
                     label=f"decision-v11-test-{index:06d}",
                     run_command=task_spec(index, "test").run_command,
                     env_vars={calibrate.SECRET_NAME: "redacted"},
                     runtime_id="rt_one")
                 for index in range(calibrate.TASKS)]
        client = Obj(specs=Obj(
            retrieve=lambda *_: Obj(name=calibrate.SPEC_NAME),
            tasks=Obj(list=lambda *_args, **_kwargs: tasks)))
        mapping = calibrate.task_map(client, "bm_example", "test")
        self.assertEqual(set(mapping.values()), set(range(calibrate.TASKS)))
        client.specs.tasks.list = lambda *_args, **_kwargs: tasks[:-1]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            calibrate.task_map(client, "bm_example", "test")

    def test_canonical_action_counts_shots_not_json_formatting(self) -> None:
        state = load_pilot_state(0, "test")
        self.assertEqual(state["placement"], "none")
        ball = sorted(legal_targets(state), key=int)[0]
        shot = {
            "intent": "pot", "angle_deg": 90, "power": 0.2,
            "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
            "call_ball": ball, "call_pocket": "lb",
        }
        same_shot = {
            "call_pocket": "lb", "call_ball": ball,
            "elevation_deg": 0.0, "top_spin": 0.0, "side_spin": 0.0,
            "power": 0.20, "angle_deg": 450.0, "intent": "pot",
        }
        canonical = calibrate.canonical_valid_action(json.dumps(shot), state)
        self.assertEqual(canonical,
                         calibrate.canonical_valid_action(json.dumps(same_shot, indent=2), state))
        self.assertNotEqual(canonical, calibrate.canonical_valid_action(
            json.dumps({**shot, "power": 0.3}), state))
        with self.assertRaises(ValueError):
            calibrate.canonical_valid_action('{"intent":"pot"}', state)


if __name__ == "__main__":
    unittest.main()
