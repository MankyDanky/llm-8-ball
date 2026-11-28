import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from league_v4.harness import play_episode as v4_play_episode
from league_v4.harness import observation as v4_observation
from league_v4.spec import task_spec as v4_task_spec
from league_v5.harness import observation as v5_observation
from league_v5.harness import play_episode as v5_play_episode
from league_v5.packaging import stage_runtime
from league_v5.spec import TEST_GAMES, TRAIN_GAMES, build_spec, task_spec
from physics_v3.schema import parse_shot as v3_parse_shot


ROOT = Path(__file__).resolve().parents[1]
SHOT = json.dumps({
    "intent": "safety", "angle_deg": 90.0, "power": 0.5,
    "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
})


class StopAfterObservation(Exception):
    pass


class LeagueV5ParityTest(unittest.TestCase):
    def test_same_openings_actions_physics_and_reward_for_identical_shot(self):
        # One physical transition is enough to verify the wrapper did not
        # change v4 game creation, parser, or scoring behavior.
        from league_v5.harness import new_game

        self.assertIs(v3_parse_shot, __import__("league_v5.harness", fromlist=["parse_shot"]).parse_shot)
        self.assertEqual(new_game(0, "test").opening_sha256,
                         new_game(1, "test").opening_sha256)
        policy = lambda task, prompt: SHOT
        for episode_id in (0, 1):
            v4 = v4_play_episode(episode_id, "test", policy, policy, max_shots=1)
            v5 = v5_play_episode(episode_id, "test", policy, policy, max_shots=1)
            self.assertEqual(v5, v4)

    def test_only_learner_observation_changes(self):
        from league_v5.harness import new_game

        game0 = new_game(0, "test")
        self.assertEqual(v5_observation(game0, 0).splitlines()[0],
                         v4_observation(game0, 0).splitlines()[0])
        self.assertNotEqual(v5_observation(game0, 0), v4_observation(game0, 0))
        self.assertIn("Balls (cue first, then numeric ID)", v5_observation(game0, 0))

        captured = []

        def actor(task, prompt):
            captured.append(("actor", prompt))
            raise StopAfterObservation

        def opponent(task, prompt):
            captured.append(("opponent", prompt))
            raise StopAfterObservation

        with self.assertRaises(StopAfterObservation):
            v5_play_episode(0, "test", actor, opponent, max_shots=1)
        self.assertEqual(captured[-1], ("actor", v5_observation(game0, 0)))

        game1 = new_game(1, "test")
        with self.assertRaises(StopAfterObservation):
            v5_play_episode(1, "test", actor, opponent, max_shots=1)
        self.assertEqual(captured[-1], ("opponent", v4_observation(game1, 0)))

    def test_spec_uses_exact_v4_task_ids_and_opponent_secret(self):
        self.assertEqual((TRAIN_GAMES, TEST_GAMES), (1000, 80))
        for split, index in (("train", 0), ("train", 999),
                             ("test", 0), ("test", 79)):
            old = v4_task_spec(index, split, opponent="frozen",
                               deployment_id="dpy_abc")
            new = task_spec(index, split, opponent="frozen",
                            deployment_id="dpy_abc")
            self.assertEqual(old.split, new.split)
            self.assertEqual(old.env_vars, new.env_vars)
            self.assertEqual(old.run_command.replace("league_v4/harness.py",
                                                     "league_v5/harness.py"),
                             new.run_command)
        self.assertEqual(len(build_spec(opponent="frozen",
                                        deployment_id="dpy_abc").tasks), 1080)

    def test_packaging_copies_frozen_openings_and_current_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = stage_runtime(temporary)
            for package, name in (("league_v4", "openings.jsonl"),
                                  ("play", "server.py")):
                source = ROOT / package / name
                dest = root / package / name
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(),
                                 hashlib.sha256(dest.read_bytes()).digest())


if __name__ == "__main__":
    unittest.main()
