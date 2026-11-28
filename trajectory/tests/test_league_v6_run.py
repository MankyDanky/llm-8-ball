"""Local-only checks for the v6 Trajectory launch gates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import league_v6_run as launch


def args(*values: str):
    return launch.parser().parse_args(["plan", *values])


def fake_source(*, project: str = "agt_ok", model: str = launch.MODEL,
                status: str = "cancelled", deployable: bool = True,
                bench_id: str = "bm_shot"):
    run = Obj(agent_id=project, base_model_slug=model, status=status,
              bench_id=bench_id)
    checkpoint = Obj(checkpoint_id="cpt_ok", training_run_id="trn_ok",
                     base_model_slug=model, is_deployable=deployable,
                     step_index=49)
    return Obj(rl=Obj(runs=Obj(retrieve=lambda _: run),
                      checkpoints=Obj(list=lambda _: [checkpoint])))


class LauncherInvariants(unittest.TestCase):
    def test_source_checkpoint_requires_explicit_exact_owner_and_deployable(self):
        selected = launch.verified_checkpoint(
            fake_source(), project="agt_ok", training_id="trn_ok",
            checkpoint_id="cpt_ok")
        self.assertEqual(selected.step_index, 49)
        # Cancelled source runs retain usable committed checkpoints.
        for client, checkpoint_id, expected_bench in (
            (fake_source(project="agt_other"), "cpt_ok", None),
            (fake_source(model="Qwen/other"), "cpt_ok", None),
            (fake_source(deployable=False), "cpt_ok", None),
            (fake_source(), "cpt_wrong", None),
            (fake_source(), "cpt_ok", "bm_other"),
        ):
            with self.subTest(checkpoint_id=checkpoint_id, client=client):
                with self.assertRaises(RuntimeError):
                    launch.verified_checkpoint(client, project="agt_ok",
                                               training_id="trn_ok",
                                               checkpoint_id=checkpoint_id,
                                               expected_bench_id=expected_bench)
        with self.assertRaises(ValueError):
            launch.verified_checkpoint(fake_source(), project="agt_ok",
                                       training_id="trn_ok", checkpoint_id="")

    def test_all_diagnostics_cover_each_opponent_in_both_seats(self):
        cases = launch.required_diagnostics(args())
        self.assertEqual(len(cases), 8)
        self.assertEqual({(split, opponent, seat) for split, opponent, seat, _ in cases},
                         {("train", opponent, seat)
                          for opponent in ("step49", "step150", "physics")
                          for seat in (0, 1)} |
                         {("test", "step49", seat) for seat in (0, 1)})
        self.assertTrue(all(episode % 2 == seat for _, _, seat, episode in cases))
        with self.assertRaises(RuntimeError):
            launch.required_diagnostics(args("--train-games", "2"))

    def test_stage_options_are_distinct_and_overrideable(self):
        pilot = launch.train_options(args("--stage", "pilot"))
        long = launch.train_options(args("--stage", "long"))
        self.assertEqual((pilot["num_steps"], pilot["learning_rate"],
                          pilot["val_num_tasks"]), (10, 3e-5, 80))
        self.assertEqual((long["num_steps"], long["learning_rate"]), (50, 2e-5))
        self.assertEqual(launch.train_options(args("--learning-rate", "1e-5",
                                                   "--val-tasks", "40"))
                         ["learning_rate"], 1e-5)
        self.assertTrue(pilot["load_weights_only"])
        self.assertEqual(pilot["max_output_tokens_per_trajectory"], 81920)
        with self.assertRaises(ValueError):
            launch.train_options(args("--val-tasks", "81"))
        with self.assertRaises(ValueError):
            launch.train_options(args("--max-concurrent", "16"))

    def test_idempotency_keys_are_stable_and_separate_from_v4(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            request = {"kind": "train", "bench_id": "bm_one"}
            first_key, first = launch.reserve(request)
            second_key, second = launch.reserve(dict(reversed(list(request.items()))))
            self.assertEqual(first_key, second_key)
            self.assertEqual(first["idempotency_key"], second["idempotency_key"])
            self.assertEqual(len(launch.read_state()["operations"]), 1)
            launch.update(first_key, run_id="trn_one")
            self.assertEqual(launch.read_state()["operations"][first_key]["run_id"],
                             "trn_one")

    def test_baseline_requires_clean_full_test_and_exact_checkpoint(self):
        run = Obj(agent_id="agt_ok", bench_id="bm_ok", base_model_slug=launch.MODEL,
                  parent_checkpoint_id="cpt_ok", status="completed",
                  total_rollouts=80, options=Obj(**launch.INFERENCE))
        live = Obj(scored_rollouts=80, failed_rollouts=0, cancelled_rollouts=0)
        progress = Obj(total_rollouts=80, remaining_rollouts=0, live=live)
        rewards = [Obj(task_id=f"task_{i}", trajectory_id=f"traj_{i}", reward=1.0)
                   for i in range(80)]
        trajectory = Obj(status="completed", termination_reason="ENV_DONE",
                         reward_components=[])
        def get_trajectory(trajectory_id: str, **_):
            episode_id = int(trajectory_id.removeprefix("traj_"))
            trajectory.reward_components = [Obj(
                name="league_v4_reward", value=1.0,
                explanation=(f'{{"split":"test","termination_reason":"ENV_DONE",'
                             f'"reward":1.0,"episode_id":{episode_id},'
                             f'"actor_seat":{episode_id % 2}}}'))]
            return trajectory
        client = Obj(evals=Obj(runs=Obj(retrieve=lambda _: run,
                                         progress=lambda _: progress),
                                rewards=Obj(list_trajectory_rewards=lambda _: rewards)),
                     trajectories=Obj(retrieve=get_trajectory))
        request = {"kind": "eval", "project": "agt_ok", "bench_id": "bm_ok",
                   "model": launch.MODEL, "checkpoint_id": "cpt_ok",
                   "options": launch.INFERENCE, "replicate": "primary"}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ):
            key, _ = launch.reserve(request)
            launch.update(key, run_id="evr_ok")
            self.assertEqual(launch.require_baseline(client, bench_id="bm_ok",
                                                     project="agt_ok",
                                                     checkpoint_id="cpt_ok",
                                                     test_games=80,
                                                     replicate="primary"), "evr_ok")
            run.parent_checkpoint_id = "cpt_wrong"
            with self.assertRaises(RuntimeError):
                launch.require_baseline(client, bench_id="bm_ok", project="agt_ok",
                                        checkpoint_id="cpt_ok", test_games=80,
                                        replicate="primary")
            run.parent_checkpoint_id = "cpt_ok"
            trajectory.termination_reason = "TRUNCATION"
            with self.assertRaises(RuntimeError):
                launch.require_baseline(client, bench_id="bm_ok", project="agt_ok",
                                        checkpoint_id="cpt_ok", test_games=80,
                                        replicate="primary")


if __name__ == "__main__":
    unittest.main()
