"""The v9 launcher must fail closed before cloud training or promotion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import league_v9_run as launch


def args(*values: str):
    return launch.parser().parse_args(["plan", *values])


class LauncherTests(unittest.TestCase):
    def test_diagnostics_cover_every_train_opponent_and_both_test_seats(self):
        cases = launch.required_diagnostics(args())
        self.assertEqual(len(cases), 10)
        self.assertEqual({(split, opponent, seat) for split, opponent, seat, _ in cases},
                         {("train", opponent, seat)
                          for opponent in ("step49", "step150", "champion", "physics")
                          for seat in (0, 1)} |
                         {("test", "step49", seat) for seat in (0, 1)})
        self.assertTrue(all(episode % 2 == seat for _, _, seat, episode in cases))
        with self.assertRaises(RuntimeError):
            launch.required_diagnostics(args("--train-games", "2"))

    def test_runtime_key_tracks_champion_and_pilot_uses_group_eight(self):
        normal = args()
        changed = args("--champion-deployment-id", "dpy_testchampion")
        self.assertNotEqual(launch.current_spec_key(normal),
                            launch.current_spec_key(changed))
        pilot = launch.train_options(normal)
        self.assertEqual((pilot["num_steps"], pilot["learning_rate"],
                          pilot["batch_size"], pilot["group_size"],
                          pilot["max_concurrent_trajectories"]),
                         (20, 1e-5, 4, 8, 40))
        self.assertEqual(pilot["val_num_tasks"], 80)
        self.assertTrue(pilot["load_weights_only"])
        self.assertEqual(launch.train_options(args("--stage", "long"))["num_steps"], 200)
        with self.assertRaises(ValueError):
            launch.train_options(args("--max-concurrent", "32"))

    def test_submission_key_is_stable_and_separate_from_v8(self):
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

    def test_baseline_requires_exact_native_reward_and_checkpoint(self):
        run = Obj(agent_id="agt_ok", bench_id="bm_ok", base_model_slug=launch.MODEL,
                  parent_checkpoint_id="cpt_ok", status="completed",
                  total_rollouts=80, options=Obj(**launch.INFERENCE))
        live = Obj(scored_rollouts=80, failed_rollouts=0, cancelled_rollouts=0)
        progress = Obj(total_rollouts=80, remaining_rollouts=0, live=live)
        rewards = [Obj(task_id=f"task_{i}", trajectory_id=f"traj_{i}", reward=0.5)
                   for i in range(80)]
        trajectory = Obj(status="completed", termination_reason="ENV_DONE",
                         reward_components=[])

        def retrieve(trajectory_id: str, **_):
            episode_id = int(trajectory_id.removeprefix("traj_"))
            trajectory.reward_components = [Obj(
                name="league_v9_reward", value=0.5,
                explanation=(f'{{"split":"test","termination_reason":"ENV_DONE",'
                             f'"reward":0.5,"episode_id":{episode_id},'
                             f'"actor_seat":{episode_id % 2}}}'))]
            return trajectory

        client = Obj(evals=Obj(runs=Obj(retrieve=lambda _: run,
                                         progress=lambda _: progress),
                                rewards=Obj(list_trajectory_rewards=lambda _: rewards)),
                     trajectories=Obj(retrieve=retrieve))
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
            run.parent_checkpoint_id = "cpt_other"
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

    def test_existing_test_spec_and_external_sft_checkpoint(self):
        client = Obj(
            specs=Obj(retrieve_readiness=lambda _: Obj(ready=True)),
            rl=Obj(
                runs=Obj(retrieve=lambda _: Obj(
                    agent_id="agt_ok", base_model_slug=launch.MODEL,
                    status="succeeded", bench_id=None)),
                checkpoints=Obj(list=lambda _: [Obj(
                    checkpoint_id="cpt_sft", training_run_id="trn_sft",
                    base_model_slug=launch.MODEL, is_deployable=True)]),
            ),
        )
        with patch("league_v9_report.task_map", return_value=({}, "rt_frozen")):
            self.assertEqual(launch.existing_test_spec(client, "bm_frozen", "rt_frozen"),
                             "bm_frozen")
            with self.assertRaisesRegex(RuntimeError, "runtime"):
                launch.existing_test_spec(client, "bm_frozen", "rt_other")
        checkpoint = launch.verified_checkpoint(
            client, project="agt_ok", training_id="trn_sft",
            checkpoint_id="cpt_sft")
        self.assertEqual(checkpoint.checkpoint_id, "cpt_sft")
        with self.assertRaisesRegex(RuntimeError, "spec"):
            launch.verified_checkpoint(
                client, project="agt_ok", training_id="trn_sft",
                checkpoint_id="cpt_sft", expected_bench_id="bm_frozen")


if __name__ == "__main__":
    unittest.main()
