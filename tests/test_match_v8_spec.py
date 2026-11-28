"""Guarded match spec keeps the paired v6 contract and audits native results."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from match_cloud_v6_run import MODELS as V6_MODELS, OPTIONS as V6_OPTIONS
from match_cloud_v8_run import (
    DEPLOYMENT_ID, GAME_COUNT, MODELS, OPTIONS, RACK_SEEDS, ROOT, SPEC_NAME,
    prepare_runtime, report_eval, task,
)
from tests.test_match_v6_report import FakeClient as V6FakeClient


class MatchV8SpecTests(unittest.TestCase):
    def test_frozen_runtime_preserves_v6_inputs_and_selects_guard(self) -> None:
        self.assertEqual(len(prepare_runtime()), 64)
        old, new = ROOT / "match_cloud_v6", ROOT / "match_cloud_v8"
        changed = [
            path.relative_to(old).as_posix()
            for path in old.rglob("*")
            if path.is_file() and path.name != "README.md" and path.suffix != ".pyc"
            and path.read_bytes() != (new / path.relative_to(old)).read_bytes()
        ]
        self.assertEqual(sorted(changed), ["physics_v2/engine.py"])
        self.assertEqual((new / "physics_v2/_v8_original_engine.py").read_bytes(),
                         (old / "physics_v2/engine.py").read_bytes())
        self.assertIn("physics_v8.guard", (new / "physics_v2/engine.py").read_text())
        self.assertEqual(OPTIONS, V6_OPTIONS)
        self.assertEqual(MODELS, V6_MODELS)

        tasks = [task(seed, seat, DEPLOYMENT_ID)
                 for seed in range(RACK_SEEDS) for seat in (0, 1)]
        self.assertEqual(len(tasks), GAME_COUNT)
        self.assertEqual(len({item.name for item in tasks}), GAME_COUNT)
        self.assertEqual({item.split for item in tasks}, {"test"})
        with self.assertRaisesRegex(ValueError, "pinned"):
            task(0, 0, "dpy_other")

    @staticmethod
    def fake_client() -> V6FakeClient:
        client = V6FakeClient()
        client.specs.retrieve = lambda _id: SimpleNamespace(name=SPEC_NAME)
        for item in client.tasks:
            item.label = item.label.replace("v6-league-prompt", "v8-guarded-league-prompt")
            item.env_vars["POOL_BOT_DEPLOYMENT_ID"] = DEPLOYMENT_ID
        for trajectory in client.trajectories_by_id.values():
            trajectory.status = "completed"
        client.progress.terminal_rollouts = GAME_COUNT
        client.progress.live.failed_rollouts = 0
        client.progress.live.cancelled_rollouts = 0
        return client

    def test_native_audit_requires_clean_paired_games(self) -> None:
        client = self.fake_client()
        report = report_eval(client, "bm_test", DEPLOYMENT_ID, "evr_test", "claude")
        self.assertEqual((report["qwen_wins"], report["opponent_wins"]), (100, 0))
        self.assertEqual(report["runtime_hash"], "frozen-runtime-hash")

        client.progress.live.failed_rollouts = 1
        with self.assertRaisesRegex(ValueError, "scored games"):
            report_eval(client, "bm_test", DEPLOYMENT_ID, "evr_test", "claude")
        client.progress.live.failed_rollouts = 0
        client.trajectories_by_id["trajectory-0-0"].termination_reason = "ERROR"
        with self.assertRaisesRegex(ValueError, "ERROR"):
            report_eval(client, "bm_test", DEPLOYMENT_ID, "evr_test", "claude")


if __name__ == "__main__":
    unittest.main()
