"""Focused offline checks for the sealed full-game comparison protocol."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import decision_game_gate_v13_run as launch

from decision_game_gate_v13.openings import (
    TEST_OPENINGS, TEST_SEED_BASE, audit_prior_openings, verify_openings,
)
from decision_game_gate_v13.report import (
    BASELINE_CHECKPOINT_ID, FinalRun, collect_pages, compare_runs, task_map,
)
from decision_game_gate_v13.spec import SPEC_NAME, TEST_GAMES, build_spec


class GateProtocolTests(unittest.TestCase):
    @staticmethod
    def pages(items: list[object]):
        class Page:
            def __init__(self, offset: int):
                self.items = items[offset:offset + 200]
                self.has_more = offset + 200 < len(items)
                self.next_cursor = str(offset + 200) if self.has_more else None
                self.offset = offset

            def get_next_page(self):
                return Page(self.offset + 200)

        return Page(0)

    def test_frozen_openings_and_complete_both_seat_spec(self) -> None:
        self.assertEqual(len(verify_openings()), 400)
        audit_prior_openings()
        spec = build_spec()
        self.assertEqual(spec.name, SPEC_NAME)
        self.assertEqual(len(spec.tasks), TEST_GAMES)
        self.assertEqual(TEST_GAMES, TEST_OPENINGS * 2)
        self.assertTrue(all(task.split == "test" for task in spec.tasks))
        self.assertEqual(len({task.run_command for task in spec.tasks}), TEST_GAMES)

    def test_800_task_map_and_paginated_rewards_are_complete(self) -> None:
        spec = build_spec()
        tasks = [Obj(task_id=f"task_{i}", run_command=task.run_command,
                     label=task.name, split="test", runtime_id="rt_gate",
                     env_vars={"POOL_MATCH_ORG_KEY": "secret_ref"})
                 for i, task in enumerate(spec.tasks)]
        client = Obj(specs=Obj(
            retrieve=lambda _: Obj(name=SPEC_NAME),
            tasks=Obj(list=lambda _bench, *, split, limit:
                      self.pages([] if split == "train" else tasks)),
            runtimes=Obj(list=lambda _: [Obj(runtime_id="rt_gate",
                                            content_hash="runtime_hash")])))
        mapping, runtime, digest = task_map(client, "bm_gate")
        self.assertEqual((len(mapping), runtime, digest),
                         (800, "rt_gate", "runtime_hash"))
        self.assertEqual(mapping["task_799"], (TEST_SEED_BASE + 399, 1))
        self.assertEqual(len(collect_pages(self.pages(list(range(800))),
                                           expected=800, label="rewards")), 800)
        tasks.pop()
        with self.assertRaisesRegex(ValueError, "expected 800 rows"):
            task_map(client, "bm_gate")

    def test_candidate_selection_is_immutable_before_gate_submission(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ), patch.object(launch, "project_id", return_value="agt_gate"), patch.object(
            launch, "verified_checkpoint"
        ):
            client = Obj()
            launch.do_select(client, checkpoint_id="cpt_pilot1", digest="runtime-a")
            self.assertEqual(launch.require_selection(digest="runtime-a")["checkpoint_id"],
                             "cpt_pilot1")
            launch.do_select(client, checkpoint_id="cpt_pilot1", digest="runtime-a")
            with self.assertRaisesRegex(RuntimeError, "different frozen candidate"):
                launch.do_select(client, checkpoint_id="cpt_pilot2", digest="runtime-a")
            with self.assertRaisesRegex(RuntimeError, "runtime changed"):
                launch.require_selection(digest="runtime-b")

    def test_diagnostic_requires_a_real_simulated_shot(self) -> None:
        task = Obj(status="completed", termination_reason="ENV_DONE",
                   reward=0.0, trajectory_id="traj_diagnostic", task_id="task_0")
        client = Obj(diagnostics=Obj(
            get_status=lambda _: Obj(status="completed"),
            get_diagnostics=lambda _: Obj(failure=None, tasks=[task])))
        with patch.object(launch, "audit_reward", return_value={"shots": 0}) as audit:
            self.assertFalse(launch.native_diagnostic(client, "diag_0", seat=0))
            self.assertEqual(audit.call_args.args[2], (TEST_SEED_BASE, 0))
            audit.return_value = {"shots": 1}
            self.assertTrue(launch.native_diagnostic(client, "diag_0", seat=0))
        task.trajectory_id = None
        self.assertFalse(launch.native_diagnostic(client, "diag_0", seat=0))

    @staticmethod
    def fake_pair(*, improved_racks: int, invalid_racks: int = 0) -> tuple[FinalRun, FinalRun]:
        baseline_rows = {}
        candidate_rows = {}
        for rack in range(TEST_OPENINGS):
            seed = TEST_SEED_BASE + rack
            for seat in (0, 1):
                identity = (seed, seat)
                shared = {"opening_sha256": f"hash-{seed}"}
                baseline_rows[identity] = {
                    **shared, "outcome": 0.0,
                    "ending": "invalid_actor_shot" if rack < invalid_racks
                    else "eight_ball",
                }
                candidate_rows[identity] = {
                    **shared, "outcome": float(rack < improved_racks),
                    "ending": "eight_ball",
                }

        def make(checkpoint: str, rows: dict, wins: int) -> FinalRun:
            return FinalRun(
                run_id="run-" + checkpoint, bench_id="bench-v13",
                checkpoint_id=checkpoint, model="Qwen/Qwen3.6-35B-A3B",
                options=("off", 0.0), runtime_id="runtime-v13",
                runtime_hash="content-hash-v13", opponent_deployment_id="dpy_frozen",
                rows=rows,
                summary={"wins": wins, "actor_fouls": 0,
                         "invalid_actor_shot_losses": invalid_racks * 2,
                         "shot_limit_draws": 0},
            )

        return (make(BASELINE_CHECKPOINT_ID, baseline_rows, 0),
                make("cpt_newpilot", candidate_rows, improved_racks * 2))

    def test_paired_rack_gate_and_invalid_forfeit_sensitivity(self) -> None:
        baseline, candidate = self.fake_pair(improved_racks=80, invalid_racks=10)
        result = compare_runs(baseline, candidate,
                              candidate_checkpoint_id="cpt_newpilot",
                              bootstrap_samples=1000)
        self.assertEqual(result["paired_games"], 800)
        self.assertAlmostEqual(result["candidate_minus_baseline_win_rate"], 0.2)
        self.assertTrue(result["primary_gate"]["passes"])
        sensitivity = result["invalid_forfeit_sensitivity_diagnostic"]
        self.assertEqual(sensitivity["clean_paired_racks"], 390)
        self.assertEqual(sensitivity["excluded_paired_racks"], 10)
        self.assertLess(sensitivity["candidate_minus_baseline_win_rate"], 0.2)

    def test_zero_improvement_fails_primary_gate(self) -> None:
        baseline, candidate = self.fake_pair(improved_racks=0)
        result = compare_runs(baseline, candidate,
                              candidate_checkpoint_id="cpt_newpilot",
                              bootstrap_samples=100)
        self.assertEqual(result["paired_opening_bootstrap_win_rate_95_percent_interval"],
                         [0.0, 0.0])
        self.assertFalse(result["primary_gate"]["passes"])

    def test_different_opening_is_rejected(self) -> None:
        baseline, candidate = self.fake_pair(improved_racks=80)
        candidate.rows[(TEST_SEED_BASE, 0)]["opening_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Opening differs"):
            compare_runs(baseline, candidate,
                         candidate_checkpoint_id="cpt_newpilot",
                         bootstrap_samples=100)


if __name__ == "__main__":
    unittest.main()
