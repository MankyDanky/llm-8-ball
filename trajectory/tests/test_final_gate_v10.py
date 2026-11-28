"""Local isolation and native comparison checks for the sealed final gate."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

from final_gate_v10.openings import (TEST_OPENINGS, TEST_SEED_BASE,
                                     audit_prior_openings, verify_openings)
from final_gate_v10.packaging import stage_runtime
from final_gate_v10.report import (BASELINE_CHECKPOINT_ID, FinalRun,
                                   compare_runs)
from final_gate_v10.spec import TEST_GAMES, build_spec
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT


class FinalGateTests(unittest.TestCase):
    def test_fresh_openings_and_complete_seat_pairs(self) -> None:
        rows = verify_openings()
        self.assertEqual(len(rows), 100)
        self.assertEqual(set(rows), set(range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS)))
        audit_prior_openings()
        spec = build_spec()
        self.assertEqual((TEST_GAMES, len(spec.tasks)), (200, 200))
        self.assertEqual({task.split for task in spec.tasks}, {"test"})
        self.assertEqual(len({task.name for task in spec.tasks}), 200)
        for episode, task in enumerate(spec.tasks):
            self.assertIn(f"--episode-id {episode} ", task.run_command)
            self.assertIn(DEFAULT_STEP49_DEPLOYMENT, task.run_command)

    def test_staged_runtime_uses_guard_and_new_opening_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-final-v10-test-") as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v2" / "_v8_original_engine.py").is_file())
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertEqual(len((root / "league_v4" / "openings.jsonl").read_text().splitlines()), 100)
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            result = subprocess.run(
                [sys.executable, "-c",
                 "from league_v4.harness import episode_identity, new_game; "
                 "from physics_v2.engine import simulate; "
                 "print(episode_identity(0, 'test'), len(new_game(0, 'test').balls), "
                 "simulate.__module__)"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertIn(str(TEST_SEED_BASE), result.stdout)
            self.assertIn("physics_v8.guard", result.stdout)

    def test_report_comparison_requires_exact_baseline_and_runtime(self) -> None:
        openings = verify_openings()
        base_rows = {}
        candidate_rows = {}
        for rack in range(TEST_OPENINGS):
            seed = TEST_SEED_BASE + rack
            for seat in (0, 1):
                identity = (seed, seat)
                base = float(seat == 0)
                improved = 1.0 if seat == 1 and rack < 20 else base
                common = {"opening_sha256": openings[seed]["state_sha256"]}
                base_rows[identity] = common | {"outcome": base}
                candidate_rows[identity] = common | {"outcome": improved}
        base_summary = {"wins": 100, "actor_fouls": 10,
                        "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        candidate_summary = {"wins": 120, "actor_fouls": 8,
                             "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        common = dict(bench_id="bm_final", model="Qwen/Qwen3.6-35B-A3B",
                      options=("off", 0.0), runtime_id="rt_final", runtime_hash="hash_final",
                      opponent_deployment_id=DEFAULT_STEP49_DEPLOYMENT)
        baseline = FinalRun("evr_base", checkpoint_id=BASELINE_CHECKPOINT_ID,
                            rows=base_rows, summary=base_summary, **common)
        candidate = FinalRun("evr_candidate", checkpoint_id="cpt_new",
                             rows=candidate_rows, summary=candidate_summary, **common)
        report = compare_runs(baseline, candidate, bootstrap_samples=300)
        self.assertEqual(report["candidate_minus_baseline_match_score"], 0.1)
        self.assertEqual((report["baseline_wins"], report["candidate_wins"]), (100, 120))
        self.assertGreater(report["paired_opening_bootstrap_match_score_95_percent_interval"][0], 0)
        with self.assertRaises(ValueError):
            compare_runs(baseline, FinalRun(**(candidate.__dict__ | {"runtime_id": "rt_changed"})))
        with self.assertRaises(ValueError):
            compare_runs(FinalRun(**(baseline.__dict__ | {"checkpoint_id": "cpt_other"})), candidate)


if __name__ == "__main__":
    unittest.main()
