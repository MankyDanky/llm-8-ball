"""Offline parity checks for the paired v7 full-game observation gate."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from league_v4.harness import episode_identity, new_game
from league_v4.harness import observation as v4_observation
from league_v4.harness import play_episode as v4_play_episode
from league_v4.spec import task_spec as v4_task_spec
from league_v7.harness import learner_observation, observation as v7_observation
from league_v7.harness import play_episode as v7_play_episode
from league_v7.packaging import runtime_digest, stage_runtime
from league_v7.spec import CONTROL_SPEC_NAME, SPEC_NAME, TEST_GAMES, build_pair
from league_v7_report import task_map
from physics_v3.schema import parse_shot as v4_parse_shot


ROOT = Path(__file__).resolve().parents[1]
SHOT = json.dumps({
    "intent": "safety", "angle_deg": 90.0, "power": 0.5,
    "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
})


class StopAfterObservation(Exception):
    pass


class LeagueV7ParityTest(unittest.TestCase):
    def test_identical_v4_transition_parser_and_reward_for_fixed_actions(self):
        from league_v7.harness import parse_shot

        self.assertIs(parse_shot, v4_parse_shot)
        policy = lambda task, prompt: SHOT
        for episode_id in (0, 1):
            baseline = v4_play_episode(episode_id, "test", policy, policy,
                                       max_shots=1)
            for variant in ("v4", "v7"):
                candidate = v7_play_episode(
                    episode_id, "test", policy, policy,
                    learner_prompt=variant, max_shots=1)
                self.assertEqual(candidate, baseline)

    def test_only_learner_receives_v7_observation(self):
        game0 = new_game(0, "test")
        self.assertEqual(learner_observation(game0, 0, "v4"),
                         v4_observation(game0, 0))
        self.assertEqual(learner_observation(game0, 0, "v7"),
                         v7_observation(game0, 0))
        self.assertEqual(v7_observation(game0, 0).splitlines()[0],
                         v4_observation(game0, 0).splitlines()[0])
        self.assertNotEqual(v7_observation(game0, 0), v4_observation(game0, 0))

        captured = []

        def actor(task, prompt):
            captured.append(("actor", prompt))
            raise StopAfterObservation

        def opponent(task, prompt):
            captured.append(("opponent", prompt))
            raise StopAfterObservation

        with self.assertRaises(StopAfterObservation):
            v7_play_episode(0, "test", actor, opponent, max_shots=1)
        self.assertEqual(captured[-1], ("actor", v7_observation(game0, 0)))

        game1 = new_game(1, "test")
        with self.assertRaises(StopAfterObservation):
            v7_play_episode(1, "test", actor, opponent, max_shots=1)
        self.assertEqual(captured[-1], ("opponent", v4_observation(game1, 0)))

    def test_control_and_treatment_cover_same_80_v4_test_episodes(self):
        self.assertEqual(TEST_GAMES, 80)
        control, candidate = build_pair(deployment_id="dpy_abc")
        self.assertEqual((control.name, candidate.name),
                         (CONTROL_SPEC_NAME, SPEC_NAME))
        self.assertEqual(len(control.tasks), len(candidate.tasks))
        self.assertEqual(len(candidate.tasks), TEST_GAMES)
        self.assertEqual({task.split for task in candidate.tasks}, {"test"})
        for i, (old, new) in enumerate(zip(control.tasks, candidate.tasks)):
            v4 = v4_task_spec(i, "test", opponent="frozen",
                              deployment_id="dpy_abc")
            self.assertEqual((old.name, new.name),
                             (f"league-v7-test-{i:05d}",) * 2)
            self.assertEqual((old.split, new.split), (v4.split, v4.split))
            self.assertEqual(old.env_vars, new.env_vars)
            self.assertEqual(old.env_vars, v4.env_vars)
            self.assertEqual(
                old.run_command.replace("league_v7/harness.py",
                                        "league_v4/harness.py")
                .removesuffix(" --learner-prompt v4"),
                v4.run_command,
            )
            self.assertEqual(new.run_command,
                             old.run_command.replace("--learner-prompt v4",
                                                     "--learner-prompt v7"))
            self.assertEqual(episode_identity(i, "test"),
                             (980000000 + i // 2, i % 2))

    def test_one_staged_runtime_is_deterministic_and_uses_frozen_sources(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            one, two = stage_runtime(first), stage_runtime(second)
            self.assertEqual(runtime_digest(one), runtime_digest(two))
            for package, name, source in (
                ("league_v4", "openings.jsonl", ROOT / "league_v4" / "openings.jsonl"),
                ("play", "server.py", ROOT / "match_cloud_v5" / "play" / "server.py"),
                ("physics_v3", "prompt.py", ROOT / "match_cloud_v5" / "physics_v3" / "prompt.py"),
            ):
                self.assertEqual(
                    hashlib.sha256((one / package / name).read_bytes()).digest(),
                    hashlib.sha256(source.read_bytes()).digest(),
                )
            with self.assertRaises(ValueError):
                stage_runtime(one)

    def test_report_accepts_complete_paired_manifest_and_rejects_wrong_prompt(self):
        control, candidate = build_pair(deployment_id="dpy_abc")

        def client_for(spec):
            tasks = [SimpleNamespace(
                task_id=f"task_{i}", label=task.name, split=task.split,
                run_command=task.run_command, env_vars=task.env_vars,
                runtime_id="runtime_one",
            ) for i, task in enumerate(spec.tasks)]
            return SimpleNamespace(specs=SimpleNamespace(
                retrieve=lambda bench_id: SimpleNamespace(name=spec.name),
                tasks=SimpleNamespace(list=lambda *args, **kwargs: tasks),
            ))

        for spec, prompt in ((control, "v4"), (candidate, "v7")):
            mapping, opponent_id, runtime_id = task_map(
                client_for(spec), "bench_example", prompt)
            self.assertEqual(len(mapping), 80)
            self.assertEqual(mapping["task_79"], (980000039, 1))
            self.assertEqual((opponent_id, runtime_id),
                             ("dpy_abc", "runtime_one"))
        with self.assertRaises(ValueError):
            task_map(client_for(control), "bench_example", "v7")


if __name__ == "__main__":
    unittest.main()
