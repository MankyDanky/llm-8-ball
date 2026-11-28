"""Long-horizon training rewards and policy-seat isolation."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from league_v3.harness import (
    SHAPING_WEIGHT, actor_shot_quality, episode_identity, match_reward,
    new_game, observation, play_episode,
)
from league_v3.opponents import PhysicsSearchOpponent, Reply
from league_v3.packaging import stage_runtime
from league_v3.spec import build_spec, task_spec
from physics_v2.engine import load_task
from physics_v3.schema import parse_shot
from play.server import Game


POT = {
    "intent": "pot", "angle_deg": 114.57008465493118, "power": 0.28,
    "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
    "call_ball": "1", "call_pocket": "lc",
}


class TwoTurnGame:
    """Controlled state transition for attribution checks without network calls."""

    def __init__(self):
        self.turn = 0
        self.winner = None
        self.groups = ["open", "open"]
        self.history = []
        self.last = None
        self.shots = []

    def task(self, player=None):
        del player
        return load_task(2)

    def play(self, raw, *, include_animation):
        assert not include_animation
        self.shots.append(json.loads(raw))
        self.last = {
            "player": self.turn, "pocketed": [], "foul": False,
            "called_pot": False, "first_hit": "1",
        }
        self.history.append(self.last)
        self.turn = 1 - self.turn


class LeagueTests(unittest.TestCase):
    def test_train_test_seeds_disjoint_and_seats_paired(self):
        self.assertEqual(episode_identity(0, "train"), (780_000_000, 0))
        self.assertEqual(episode_identity(1, "train"), (780_000_000, 1))
        self.assertNotEqual(episode_identity(0, "train")[0],
                            episode_identity(0, "test")[0])
        game_a, game_b = new_game(0, "train"), new_game(1, "train")
        self.assertEqual(game_a.balls, game_b.balls)
        self.assertIn("Your group: open; opponent group: open", observation(game_a, 0))

    def test_only_designated_seat_uses_trainable_actor(self):
        for episode_id, expected_actor_turn in ((0, 0), (1, 1)):
            calls = []

            def actor(task, text):
                calls.append(("actor", text))
                return json.dumps(POT)

            def opponent(task, text):
                calls.append(("opponent", text))
                return json.dumps(POT)

            game = TwoTurnGame()
            result = play_episode(episode_id, "train", actor, opponent,
                                  max_shots=2, game=game)
            self.assertEqual(calls[expected_actor_turn][0], "actor")
            self.assertEqual(calls[1 - expected_actor_turn][0], "opponent")
            self.assertEqual(len([call for call in calls if call[0] == "actor"]), 1)
            self.assertEqual(result.shots, 2)
            self.assertEqual(result.actor_shots, 1)
            self.assertEqual(result.opponent_shots, 1)
            self.assertEqual(result.outcome, 0.5)
            self.assertEqual(result.ending, "shot_limit")
            self.assertNotIn("intent", game.shots[0])  # playable Game receives canonical controls

    def test_invalid_actor_loses_but_truncation_is_not_misgraded(self):
        never_called = lambda task, text: self.fail("Opponent should not move")
        invalid = play_episode(0, "train", lambda task, text: '{"side":90}',
                               never_called, game=TwoTurnGame())
        self.assertEqual(invalid.ending, "invalid_actor_shot")
        self.assertEqual(invalid.winner, 1)
        self.assertEqual(invalid.reward, 0.0)
        self.assertEqual(invalid.termination_reason, "ENV_DONE")
        self.assertIn("Unknown shot field", invalid.invalid_action)

        cutoff = play_episode(0, "train", lambda task, text: Reply("", "length"),
                              never_called, game=TwoTurnGame())
        self.assertEqual(cutoff.termination_reason, "TRUNCATION")
        self.assertIsNone(cutoff.reward)
        self.assertIsNone(cutoff.outcome)

    def test_opponent_truncation_is_error_instead_of_free_actor_win(self):
        never_called = lambda task, text: self.fail("Actor should not move")
        cutoff = play_episode(1, "train", never_called,
                              lambda task, text: Reply("", "length"),
                              game=TwoTurnGame())
        self.assertEqual(cutoff.termination_reason, "ERROR")
        self.assertIsNone(cutoff.reward)

    def test_terminal_outcome_dominates_shaping(self):
        self.assertLessEqual(match_reward(0.0, [1.0])[0], SHAPING_WEIGHT)
        self.assertGreaterEqual(match_reward(1.0, [0.0])[0], 1 - SHAPING_WEIGHT)
        self.assertLess(match_reward(0.0, [1.0])[0],
                        match_reward(0.5, [0.0])[0])
        self.assertLess(match_reward(0.5, [1.0])[0],
                        match_reward(1.0, [0.0])[0])

    def test_shaping_uses_real_called_pot_and_turn_transition(self):
        task = load_task(2)
        parsed = parse_shot(json.dumps(POT), task)
        game = Game()
        game.balls = task["balls"]
        game.phase = task["phase"]
        game.placement = task["placement"]
        game.groups = ["open", "open"]
        game.play(json.dumps({k: v for k, v in parsed.payload.items() if k != "intent"}),
                  include_animation=False)
        self.assertTrue(game.last["called_pot"])
        self.assertEqual(game.turn, 0)
        self.assertEqual(game.groups, ["solids", "stripes"])
        self.assertEqual(actor_shot_quality(task, parsed, game.last), 0.80)

    def test_fixed_search_opponent_returns_valid_full_control_shot(self):
        opponent = PhysicsSearchOpponent(max_simulations=6)
        task = load_task(2)
        reply = opponent(task, "")
        self.assertEqual(reply, opponent(task, ""))
        parsed = parse_shot(reply.raw, task)
        self.assertEqual(parsed.intent, "pot")
        self.assertEqual(set(("angle_deg", "power", "side_spin", "top_spin",
                              "elevation_deg", "call_ball", "call_pocket")) <=
                         parsed.payload.keys(), True)

    def test_cloud_context_contains_importable_game_and_league(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = stage_runtime(temporary)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root) + os.pathsep + str(root / "physics_v2")
            result = subprocess.run(
                [sys.executable, "-c",
                 "from league_v3.harness import new_game; "
                 "from physics_v3.schema import parse_shot; "
                 "g=new_game(0,'train'); "
                 "print(g.task()['phase'],len(g.balls))"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(result.stdout.strip(), "break 16")
            self.assertTrue((Path(root) / "Dockerfile").is_file())

    def test_spec_requires_paired_seats_and_separate_frozen_secret(self):
        spec = build_spec(train_games=4, test_games=2)
        self.assertEqual(len(spec.tasks), 6)
        self.assertEqual([task.split for task in spec.tasks],
                         ["train"] * 4 + ["test"] * 2)
        with self.assertRaisesRegex(ValueError, "even seat pairs"):
            build_spec(train_games=3, test_games=2)
        frozen = task_spec(0, "train", opponent="frozen",
                           deployment_id="dpy_123abc")
        self.assertIn("POOL_MATCH_ORG_KEY", frozen.env_vars)
        self.assertNotIn("model policy", frozen.run_command)


if __name__ == "__main__":
    unittest.main()
