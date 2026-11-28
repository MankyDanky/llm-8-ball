"""Local isolation and native comparison checks for the frozen replication."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace as Obj

from replication_gate_v12.openings import (TEST_OPENINGS, TEST_SEED_BASE,
                                     audit_prior_openings, verify_openings)
from replication_gate_v12.packaging import stage_runtime
from replication_gate_v12.report import (BASELINE_CHECKPOINT_ID,
                                         CANDIDATE_CHECKPOINT_ID, FinalRun,
                                         collect_pages, compare_runs, task_map)
from replication_gate_v12.spec import SPEC_NAME, TEST_GAMES, build_spec
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT


class ReplicationGateTests(unittest.TestCase):
    @staticmethod
    def pages(items: list[object], *, cursor_override: str | None = None):
        class Page:
            def __init__(self, offset: int):
                self.items = items[offset:offset + 200]
                self.has_more = offset + 200 < len(items)
                self.next_cursor = (cursor_override or str(offset + 200)) if self.has_more else None
                self.offset = offset

            def get_next_page(self):
                return Page(self.offset + 200)

        return Page(0)

    def test_paginated_800_task_map_rejects_missing_or_duplicate_tasks(self) -> None:
        spec = build_spec()
        tasks = [Obj(task_id=f"task_{i}", run_command=task.run_command,
                     label=task.name, split="test", runtime_id="rt_replication",
                     env_vars={"POOL_MATCH_ORG_KEY": "secret_ref"})
                 for i, task in enumerate(spec.tasks)]
        calls = []

        def task_list(_bench_id, *, split, limit):
            calls.append((split, limit))
            return self.pages([] if split == "train" else tasks)

        client = Obj(specs=Obj(
            retrieve=lambda _: Obj(name=SPEC_NAME),
            tasks=Obj(list=task_list),
            runtimes=Obj(list=lambda _: [Obj(runtime_id="rt_replication",
                                            content_hash="runtime_hash")])))
        mapping, runtime, digest = task_map(client, "bm_replication")
        self.assertEqual((len(mapping), runtime, digest),
                         (800, "rt_replication", "runtime_hash"))
        self.assertEqual(calls, [("train", 1), ("test", 200)])
        self.assertEqual(mapping["task_799"], (TEST_SEED_BASE + 399, 1))
        missing = tasks.pop()
        with self.assertRaisesRegex(ValueError, "expected 800 rows"):
            task_map(client, "bm_replication")
        tasks.append(missing)
        tasks[799] = Obj(**(tasks[799].__dict__ | {"task_id": "task_0"}))
        with self.assertRaisesRegex(ValueError, "duplicate task"):
            task_map(client, "bm_replication")

    def test_paginated_rewards_require_complete_unique_continuation(self) -> None:
        rewards = [Obj(task_id=f"task_{i}", trajectory_id=f"traj_{i}")
                   for i in range(800)]
        self.assertEqual(len(collect_pages(self.pages(rewards), expected=800,
                                           label="rewards")), 800)
        with self.assertRaisesRegex(ValueError, "expected 800 rows"):
            collect_pages(self.pages(rewards[:-1]), expected=800, label="rewards")
        broken = self.pages(rewards, cursor_override="same")
        with self.assertRaisesRegex(ValueError, "repeated"):
            collect_pages(broken, expected=800, label="rewards")

    def test_fresh_openings_and_complete_seat_pairs(self) -> None:
        rows = verify_openings()
        self.assertEqual(len(rows), 400)
        self.assertEqual(set(rows), set(range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS)))
        audit_prior_openings()
        spec = build_spec()
        self.assertEqual((TEST_GAMES, len(spec.tasks)), (800, 800))
        self.assertEqual({task.split for task in spec.tasks}, {"test"})
        self.assertEqual(len({task.name for task in spec.tasks}), 800)
        for episode, task in enumerate(spec.tasks):
            self.assertIn(f"--episode-id {episode} ", task.run_command)
            self.assertIn(DEFAULT_STEP49_DEPLOYMENT, task.run_command)

    def test_staged_runtime_uses_guard_and_new_opening_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-replication-v12-test-") as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v2" / "_v8_original_engine.py").is_file())
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertEqual(len((root / "league_v4" / "openings.jsonl").read_text().splitlines()), 400)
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
                improved = 1.0 if seat == 1 and rack < 80 else base
                common = {"opening_sha256": openings[seed]["state_sha256"]}
                base_rows[identity] = common | {"outcome": base}
                candidate_rows[identity] = common | {"outcome": improved}
        base_summary = {"wins": 400, "actor_fouls": 10,
                        "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        candidate_summary = {"wins": 480, "actor_fouls": 8,
                             "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        common = dict(bench_id="bm_final", model="Qwen/Qwen3.6-35B-A3B",
                      options=("off", 0.0), runtime_id="rt_final", runtime_hash="hash_final",
                      opponent_deployment_id=DEFAULT_STEP49_DEPLOYMENT)
        baseline = FinalRun("evr_base", checkpoint_id=BASELINE_CHECKPOINT_ID,
                            rows=base_rows, summary=base_summary, **common)
        candidate = FinalRun("evr_candidate", checkpoint_id=CANDIDATE_CHECKPOINT_ID,
                             rows=candidate_rows, summary=candidate_summary, **common)
        report = compare_runs(baseline, candidate, bootstrap_samples=300)
        self.assertEqual(report["candidate_minus_baseline_match_score"], 0.1)
        self.assertEqual((report["baseline_wins"], report["candidate_wins"]), (400, 480))
        self.assertGreater(report["paired_opening_bootstrap_match_score_95_percent_interval"][0], 0)
        self.assertTrue(report["primary_gate"]["passes"])
        self.assertFalse(compare_runs(baseline, FinalRun(**(candidate.__dict__ | {
            "rows": base_rows, "summary": base_summary})), bootstrap_samples=300)["primary_gate"]["passes"])
        with self.assertRaises(ValueError):
            compare_runs(baseline, FinalRun(**(candidate.__dict__ | {"runtime_id": "rt_changed"})))
        with self.assertRaises(ValueError):
            compare_runs(FinalRun(**(baseline.__dict__ | {"checkpoint_id": "cpt_other"})), candidate)
        with self.assertRaises(ValueError):
            compare_runs(baseline, FinalRun(**(candidate.__dict__ | {"checkpoint_id": "cpt_other"})))


if __name__ == "__main__":
    unittest.main()
