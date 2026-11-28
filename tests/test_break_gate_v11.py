"""Local physics, isolation, packaging, and native-audit checks for v11."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from break_gate_v11.harness import play_episode
from break_gate_v11.openings import (
    OPENINGS_SHA256, PROBE_ACTION, TEST_OPENINGS, TEST_SEED_BASE,
    audit_prior_openings, audit_probe_diversity, geometry_hash, verify_openings,
)
from break_gate_v11.packaging import stage_runtime
from break_gate_v11.report import (
    BASELINE_CHECKPOINT_ID, FinalRun, audit_reward, compare_runs,
)
from break_gate_v11.spec import TEST_GAMES, build_spec
from league_v8.spec import DEFAULT_STEP49_DEPLOYMENT
from physics_v2.engine import validate_task
from play.rack import make_varied_break
from play.server import make_break


class BreakGateV11Tests(unittest.TestCase):
    def test_frozen_legal_racks_and_complete_seat_pairs(self) -> None:
        rows = verify_openings()
        self.assertEqual(len(rows), 100)
        self.assertEqual(set(rows), set(range(TEST_SEED_BASE, TEST_SEED_BASE + TEST_OPENINGS)))
        self.assertEqual(len(OPENINGS_SHA256), 64)
        audit_prior_openings()
        for seed, row in rows.items():
            self.assertEqual(row["balls"], make_varied_break(seed)["balls"])
            self.assertEqual(row["rack_ids"]["2,1"], "8")
            corners = (int(row["rack_ids"]["4,0"]), int(row["rack_ids"]["4,4"]))
            self.assertEqual(sum(number < 8 for number in corners), 1)
            validate_task({"phase": "break", "placement": "behind_line",
                           "group": "open", "balls": row["balls"]})
        spec = build_spec()
        self.assertEqual((TEST_GAMES, len(spec.tasks)), (200, 200))
        self.assertEqual({task.split for task in spec.tasks}, {"test"})
        self.assertEqual(len({task.name for task in spec.tasks}), 200)
        for episode, task in enumerate(spec.tasks):
            self.assertIn(f"--episode-id {episode} ", task.run_command)
            self.assertIn(DEFAULT_STEP49_DEPLOYMENT, task.run_command)

    def test_fixed_geometry_failure_and_simulated_break_variation(self) -> None:
        # The old source builder shuffles identities but never moves the rack.
        old_geometries = {
            geometry_hash(make_break(seed, random.Random(seed))["balls"])
            for seed in range(20)
        }
        self.assertEqual(len(old_geometries), 1)
        rows = verify_openings()
        self.assertEqual(len({row["geometry_sha256"] for row in rows.values()}), 100)
        diversity = audit_probe_diversity()
        self.assertEqual(diversity["racks"], 100)
        self.assertEqual(diversity["unique_final_geometries"], 100)
        self.assertGreaterEqual(diversity["outcome_patterns"], 3)
        self.assertGreater(diversity["cue_final_x_range_m"], 0.10)

    def test_native_first_shot_is_a_break_in_both_seats(self) -> None:
        shot = json.dumps({"intent": "break", **{
            key: value for key, value in PROBE_ACTION.__dict__.items() if value is not None
        }})
        calls = []

        def actor(task: dict, observation: str) -> str:
            calls.append("actor")
            self.assertEqual(task["phase"], "break")
            self.assertIn("Phase=break", observation)
            self.assertIn("cue placement=behind_line", observation)
            return shot

        def opponent(task: dict, observation: str) -> str:
            calls.append("opponent")
            self.assertEqual(task["phase"], "break")
            self.assertIn("Phase=break", observation)
            return shot

        for episode, shooter in ((0, "actor"), (1, "opponent")):
            calls.clear()
            result = play_episode(episode, "test", actor, opponent, max_shots=1)
            summary = result.summary()
            self.assertEqual(calls, [shooter])
            self.assertEqual(summary["opening_phase"], "break")
            self.assertEqual(summary["first_shot_phase"], "break")
            self.assertEqual(summary["break_shooter"], 0)
            self.assertEqual(summary["rack_seed"], TEST_SEED_BASE)
            self.assertEqual(summary["shots"], 1)
            self.assertEqual(summary["opening_sha256"],
                             verify_openings()[TEST_SEED_BASE]["state_sha256"])
            self.assertEqual(summary["rack_geometry_sha256"],
                             verify_openings()[TEST_SEED_BASE]["geometry_sha256"])

    def test_staged_guarded_runtime_uses_identical_shared_rack(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-break-v11-test-") as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertTrue((root / "play" / "rack.py").is_file())
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            script = (
                "from break_gate_v11.harness import new_game; "
                "from play.rack import make_varied_break; "
                "from physics_v2.engine import simulate; "
                f"a=new_game(0,'test'); b=make_varied_break({TEST_SEED_BASE}); "
                "print(a.phase,a.placement,a.balls==b['balls'],simulate.__module__)"
            )
            completed = subprocess.run(
                [sys.executable, "-c", script], cwd=root, env=env, text=True,
                capture_output=True, check=True,
            )
            self.assertIn("break behind_line True physics_v8.guard", completed.stdout)

    def test_native_report_rejects_fake_or_changed_break(self) -> None:
        opening = verify_openings()[TEST_SEED_BASE]
        summary = {
            "episode_id": 0, "split": "test", "rack_seed": TEST_SEED_BASE,
            "actor_seat": 0, "winner": 0, "ending": "eight_ball",
            "termination_reason": "ENV_DONE", "shots": 1,
            "actor_shots": 1, "opponent_shots": 0,
            "actor_fouls": 0, "opponent_fouls": 0,
            "actor_called_pots": 0, "opponent_called_pots": 0,
            "groups": ["open", "open"], "opening_sha256": opening["state_sha256"],
            "rack_geometry_sha256": opening["geometry_sha256"],
            "opening_phase": "break", "first_shot_phase": "break",
            "break_shooter": 0, "break_pocketed": ["8"], "break_foul": False,
            "break_first_hit": "1", "break_winner_after": 0,
            "actor_shot_quality": 1.0, "outcome": 1.0, "reward": 1.0,
            "invalid_action": None,
        }

        def client_for(native: dict) -> SimpleNamespace:
            trajectory = SimpleNamespace(
                status="completed", termination_reason="ENV_DONE",
                task_id="task-0", reward=1.0, reward_components=[
                    SimpleNamespace(name="league_v4_reward", value=1.0, weight=1,
                                    explanation=json.dumps(native)),
                    SimpleNamespace(name="league_v4_match_outcome", value=1.0,
                                    weight=0, explanation=None),
                ],
            )
            return SimpleNamespace(trajectories=SimpleNamespace(
                retrieve=lambda *_args, **_kwargs: trajectory))

        item = SimpleNamespace(task_id="task-0", trajectory_id="trj-0", reward=1.0)
        self.assertEqual(audit_reward(client_for(summary), item, (TEST_SEED_BASE, 0),
                                      opening)["first_shot_phase"], "break")
        for changed in (
            summary | {"first_shot_phase": "regular"},
            summary | {"rack_geometry_sha256": "wrong"},
            summary | {"break_winner_after": None},
        ):
            with self.assertRaises(ValueError):
                audit_reward(client_for(changed), item, (TEST_SEED_BASE, 0), opening)

    def test_report_comparison_requires_same_racks_baseline_and_runtime(self) -> None:
        openings = verify_openings()
        base_rows, candidate_rows = {}, {}
        for rack in range(TEST_OPENINGS):
            seed = TEST_SEED_BASE + rack
            for seat in (0, 1):
                identity = seed, seat
                old_outcome = float(seat == 0)
                new_outcome = 1.0 if seat == 1 and rack < 20 else old_outcome
                common = {"opening_sha256": openings[seed]["state_sha256"],
                          "rack_geometry_sha256": openings[seed]["geometry_sha256"]}
                base_rows[identity] = common | {"outcome": old_outcome}
                candidate_rows[identity] = common | {"outcome": new_outcome}
        base_summary = {"wins": 100, "actor_fouls": 10, "break_fouls": 12,
                        "eight_on_break_games": 0,
                        "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        candidate_summary = {"wins": 120, "actor_fouls": 8, "break_fouls": 10,
                             "eight_on_break_games": 0,
                             "invalid_actor_shot_losses": 0, "shot_limit_draws": 0}
        common = dict(bench_id="bm_break", model="Qwen/Qwen3.6-35B-A3B",
                      options=("off", 0.0), runtime_id="rt_break", runtime_hash="hash_break",
                      opponent_deployment_id=DEFAULT_STEP49_DEPLOYMENT)
        baseline = FinalRun("evr_base", checkpoint_id=BASELINE_CHECKPOINT_ID,
                            rows=base_rows, summary=base_summary, **common)
        candidate = FinalRun("evr_candidate", checkpoint_id="cpt_new",
                             rows=candidate_rows, summary=candidate_summary, **common)
        report = compare_runs(baseline, candidate, bootstrap_samples=300)
        self.assertEqual(report["candidate_minus_baseline_win_rate"], 0.1)
        with self.assertRaises(ValueError):
            compare_runs(baseline, FinalRun(**(candidate.__dict__ |
                                               {"runtime_hash": "changed"})))
        altered_rows = dict(candidate_rows)
        altered_rows[TEST_SEED_BASE, 0] = altered_rows[TEST_SEED_BASE, 0] | {
            "rack_geometry_sha256": "changed"}
        with self.assertRaises(ValueError):
            compare_runs(baseline, FinalRun(**(candidate.__dict__ |
                                               {"rows": altered_rows})))


if __name__ == "__main__":
    unittest.main()
