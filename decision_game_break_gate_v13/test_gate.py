"""Focused offline checks for the sealed secondary varied-break protocol."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import decision_game_break_gate_v13_run as launch

from decision_game_break_gate_v13.harness import episode_identity, new_game
from decision_game_break_gate_v13.openings import (
    TEST_OPENINGS, TEST_SEED_BASE, audit_prior_openings, verify_openings,
)
from decision_game_break_gate_v13.report import (
    BASELINE_CHECKPOINT_ID, FinalRun, compare_runs, task_map,
)
from decision_game_break_gate_v13.spec import SPEC_NAME, TEST_GAMES, build_spec


class SecondaryGateTests(unittest.TestCase):
    def test_fresh_racks_break_state_and_complete_two_seat_spec(self) -> None:
        self.assertEqual(len(verify_openings()), 100)
        audit_prior_openings()
        self.assertEqual(episode_identity(199, "test"), (TEST_SEED_BASE + 99, 1))
        game = new_game(199, "test")
        self.assertEqual((game.phase, game.placement, game.turn),
                         ("break", "behind_line", 0))
        self.assertEqual(game.groups, ["open", "open"])
        self.assertEqual(len(game.balls), 16)
        spec = build_spec()
        self.assertEqual((spec.name, len(spec.tasks)), (SPEC_NAME, TEST_GAMES))
        self.assertEqual(len({task.run_command for task in spec.tasks}), TEST_GAMES)
        self.assertTrue(all(task.split == "test" for task in spec.tasks))

    def test_task_map_checks_all_200_tasks(self) -> None:
        spec = build_spec()
        tasks = [Obj(task_id=f"task_{i}", run_command=task.run_command,
                     label=task.name, split="test", runtime_id="rt_break",
                     env_vars={"POOL_MATCH_ORG_KEY": "secret_ref"})
                 for i, task in enumerate(spec.tasks)]
        client = Obj(specs=Obj(
            retrieve=lambda _: Obj(name=SPEC_NAME),
            tasks=Obj(list=lambda _bench, *, split, limit:
                      [] if split == "train" else tasks),
            runtimes=Obj(list=lambda _: [Obj(runtime_id="rt_break",
                                            content_hash="sha256")]),
        ))
        mapping, runtime, digest = task_map(client, "bm_break")
        self.assertEqual((len(mapping), runtime, digest),
                         (200, "rt_break", "sha256"))
        self.assertEqual(mapping["task_199"], (TEST_SEED_BASE + 99, 1))
        tasks.pop()
        with self.assertRaisesRegex(ValueError, "200 unique paired games"):
            task_map(client, "bm_break")

    def test_checkpoint_binding_is_read_only_from_primary(self) -> None:
        first = {"training_id": launch.PILOT_TRAINING_ID,
                 "checkpoint_id": "cpt_pilot_1", "runtime_digest": "primary_sha"}
        second = first | {"checkpoint_id": "cpt_pilot_2"}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "secondary.json"
        ), patch.object(launch, "require_primary_selection", return_value=first) as primary:
            self.assertEqual(launch.bind_primary_selection(digest="break_sha")["checkpoint_id"],
                             "cpt_pilot_1")
            self.assertEqual(launch.require_selection(digest="break_sha")["checkpoint_id"],
                             "cpt_pilot_1")
            with self.assertRaisesRegex(RuntimeError, "runtime changed"):
                launch.require_selection(digest="other_sha")
            primary.return_value = second
            with self.assertRaisesRegex(RuntimeError, "frozen primary"):
                launch.require_selection()
            with self.assertRaisesRegex(RuntimeError, "already binds"):
                launch.bind_primary_selection(digest="break_sha")
        self.assertNotIn("select", launch.parser()._actions[1].choices)

    def test_diagnostic_requires_a_simulated_break(self) -> None:
        task = Obj(status="completed", termination_reason="ENV_DONE",
                   reward=0.0, trajectory_id="traj_diagnostic", task_id="task_1")
        client = Obj(diagnostics=Obj(
            get_status=lambda _: Obj(status="completed"),
            get_diagnostics=lambda _: Obj(failure=None, tasks=[task])))
        with patch.object(launch, "audit_reward",
                          return_value={"shots": 0, "first_shot_phase": None}) as audit:
            self.assertFalse(launch.native_diagnostic(client, "diag_1", seat=1))
            self.assertEqual(audit.call_args.args[2], (TEST_SEED_BASE, 1))
            audit.return_value = {"shots": 1, "first_shot_phase": "regular"}
            self.assertFalse(launch.native_diagnostic(client, "diag_1", seat=1))
            audit.return_value = {"shots": 1, "first_shot_phase": "break"}
            self.assertTrue(launch.native_diagnostic(client, "diag_1", seat=1))

    @staticmethod
    def pair(deltas: list[float]) -> tuple[FinalRun, FinalRun]:
        baseline_rows = {}
        candidate_rows = {}
        for rack, delta in enumerate(deltas):
            for seat in (0, 1):
                key = (TEST_SEED_BASE + rack, seat)
                common = {"opening_sha256": f"state-{rack}",
                          "rack_geometry_sha256": f"geometry-{rack}"}
                baseline_rows[key] = common | {"outcome": 1.0 if delta < 0 else 0.0}
                candidate_rows[key] = common | {"outcome": 1.0 if delta > 0 else 0.0}

        def run(checkpoint: str, rows: dict) -> FinalRun:
            return FinalRun("evr_" + checkpoint, "bm_break", checkpoint,
                            "Qwen/Qwen3.6-35B-A3B", ("off", 0.0), "rt_break",
                            "content_hash", "dpy_frozen", rows,
                            {"wins": sum(row["outcome"] == 1 for row in rows.values()),
                             "actor_fouls": 0, "eight_on_break_games": 0,
                             "break_fouls": 0, "invalid_actor_shot_losses": 0,
                             "shot_limit_draws": 0})
        return run(BASELINE_CHECKPOINT_ID, baseline_rows), run("cpt_pilot_1", candidate_rows)

    def test_secondary_gate_pass_and_material_regression(self) -> None:
        baseline, candidate = self.pair([0.0] * TEST_OPENINGS)
        report = compare_runs(baseline, candidate,
                              candidate_checkpoint_id="cpt_pilot_1",
                              bootstrap_samples=200)
        self.assertEqual(report["candidate_minus_baseline_win_rate"], 0.0)
        self.assertEqual(report["paired_opening_bootstrap_win_rate_95_percent_interval"],
                         [0.0, 0.0])
        self.assertTrue(report["secondary_gate"]["passes"])
        baseline, candidate = self.pair([-1.0] * TEST_OPENINGS)
        report = compare_runs(baseline, candidate,
                              candidate_checkpoint_id="cpt_pilot_1",
                              bootstrap_samples=200)
        self.assertFalse(report["secondary_gate"]["passes"])
        with self.assertRaisesRegex(ValueError, "frozen checkpoint"):
            compare_runs(baseline, candidate, candidate_checkpoint_id="cpt_other",
                         bootstrap_samples=20)
        candidate.rows[(TEST_SEED_BASE, 0)]["opening_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Opening differs"):
            compare_runs(baseline, candidate, candidate_checkpoint_id="cpt_pilot_1",
                         bootstrap_samples=20)


if __name__ == "__main__":
    unittest.main()
