"""The strategic-shot cloud package preserves the tested game contract."""

from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import physics_v9_run as launch
from physics_v6.spec import TRAIN_COUNT as V6_TRAIN_COUNT, TEST_COUNT as V6_TEST_COUNT
from physics_v9.packaging import stage_runtime
from physics_v9.spec import TRAIN_COUNT, TEST_COUNT, task_spec
from physics_v8.packaging import ENGINE_SHIM


class V9ShotSpecTests(unittest.TestCase):
    def test_complete_stratified_tasks_use_unchanged_full_control_harness(self):
        self.assertEqual((TRAIN_COUNT, TEST_COUNT), (V6_TRAIN_COUNT, V6_TEST_COUNT))
        self.assertEqual((TRAIN_COUNT, TEST_COUNT), (24_000, 1_200))
        self.assertIn("physics_v6.harness", task_spec(0, "train").run_command)
        self.assertIn("--split test", task_spec(TEST_COUNT - 1, "test").run_command)
        with self.assertRaises(ValueError):
            task_spec(TRAIN_COUNT, "train")

    def test_staged_engine_selects_v8_guard_and_keeps_original(self):
        with tempfile.TemporaryDirectory(prefix="pool-shot-v9-test-") as folder:
            root = stage_runtime(folder)
            self.assertEqual((root / "physics_v2" / "engine.py").read_text(), ENGINE_SHIM)
            self.assertTrue((root / "physics_v2" / "_v8_original_engine.py").is_file())
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertTrue((root / "physics_v6" / "tasks.jsonl").is_file())
            self.assertTrue((root / "physics_v3" / "schema.py").is_file())

    def test_existing_heldout_spec_requires_the_frozen_runtime(self):
        client = Obj(specs=Obj(retrieve_readiness=lambda _: Obj(ready=True)))
        with patch("physics_v9_audit.task_map", return_value=({}, "rt_frozen")):
            self.assertEqual(launch.existing_test_spec(client, "bm_frozen", "rt_frozen"),
                             "bm_frozen")
            with self.assertRaisesRegex(RuntimeError, "runtime"):
                launch.existing_test_spec(client, "bm_frozen", "rt_other")


if __name__ == "__main__":
    unittest.main()
