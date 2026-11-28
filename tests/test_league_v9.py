"""Local parity and reward gates for the strategic league candidate."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from league_v4.harness import new_game as v4_new_game, play_episode as v4_play_episode
from league_v9.harness import new_game as v9_new_game, play_episode as v9_play_episode
from league_v9.packaging import stage_runtime
from league_v9.reward import (SHAPING_WEIGHT, match_reward,
                              strategic_shot_reward, transition_quality)
from league_v9.spec import (SPEC_NAME, TEST_GAMES, TRAIN_GAMES,
                            build_spec, opponent_for_episode)
from physics_v2.engine import legal_targets


def simple_policy(task: dict, _: str) -> str:
    """Deterministic valid shot used to compare the exact game transitions."""
    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    target_id = sorted(legal_targets(task), key=int)[0]
    target = next(ball for ball in task["balls"] if ball["id"] == target_id)
    action = {
        "intent": "pot",
        "angle_deg": math.degrees(math.atan2(target["y"] - cue["y"],
                                              target["x"] - cue["x"])) % 360,
        "power": 0.45,
        "side_spin": 0.0,
        "top_spin": 0.0,
        "elevation_deg": 0.0,
        "call_ball": target_id,
        "call_pocket": "lb",
    }
    if task["placement"] != "none":
        action.update(cue_x=cue["x"], cue_y=cue["y"])
    return json.dumps(action)


class StrategicRewardTests(unittest.TestCase):
    def test_outcome_dominance_and_bounds(self) -> None:
        self.assertEqual(SHAPING_WEIGHT, 0.20)
        loss_min, _ = match_reward(0.0, [0.0])
        loss_max, _ = match_reward(0.0, [1.0])
        draw_min, _ = match_reward(0.5, [0.0])
        draw_max, _ = match_reward(0.5, [1.0])
        win_min, _ = match_reward(1.0, [0.0])
        win_max, _ = match_reward(1.0, [1.0])
        self.assertEqual((loss_min, loss_max), (0.0, 0.2))
        self.assertEqual((draw_min, draw_max), (0.4, 0.6))
        self.assertEqual((win_min, win_max), (0.8, 1.0))
        self.assertLess(loss_max, draw_min)
        self.assertLess(draw_max, win_min)
        with self.assertRaises(ValueError):
            match_reward(1.0, [1.01])

    def test_successor_quality_uses_actual_next_player(self) -> None:
        before = {"phase": "regular"}
        post_task = {"phase": "regular", "group": "solids", "balls": []}
        after = SimpleNamespace(turn=0, groups=["solids", "stripes"],
                                task=lambda: post_task)
        event = {"player": 0, "foul": False, "pocketed": ["1"],
                 "called_pot": True}
        with patch("league_v9.reward.next_pot_opportunity", return_value=0.8) as proxy:
            value, details = transition_quality(before, after, event, "pot")
        self.assertEqual(value, 0.82)
        self.assertEqual(details["successor_turn"], 0)
        proxy.assert_called_once_with(post_task)

        after.turn = 1
        post_task = {"phase": "regular", "group": "stripes", "balls": []}
        after.task = lambda: post_task
        event.update(pocketed=[], called_pot=False)
        with patch("league_v9.reward.next_pot_opportunity", return_value=0.0):
            value, details = strategic_shot_reward(before, after, event, "safety")
        self.assertEqual(value, 0.7)
        self.assertEqual(details["successor_group"], "stripes")
        with patch("league_v9.reward.next_pot_opportunity", return_value=1.0):
            value, _ = transition_quality(before, after, event, "safety")
        self.assertEqual(value, 0.15)
        event.update(foul=True)
        value, details = transition_quality(before, after, event, "safety")
        self.assertEqual((value, details["kind"]), (0.0, "foul"))


class StrategicHarnessTests(unittest.TestCase):
    def test_same_full_control_game_transitions_as_v4(self) -> None:
        old_game = v4_new_game(0, "test")
        new_game = v9_new_game(0, "test")
        old = v4_play_episode(0, "test", simple_policy, simple_policy,
                              max_shots=4, game=old_game)
        new = v9_play_episode(0, "test", simple_policy, simple_policy,
                              max_shots=4, game=new_game)
        self.assertEqual(old_game.history, new_game.history)
        self.assertEqual(old_game.balls, new_game.balls)
        self.assertEqual(old_game.groups, new_game.groups)
        self.assertEqual(old_game.turn, new_game.turn)
        for field in ("winner", "ending", "termination_reason", "shots",
                      "actor_shots", "opponent_shots", "actor_fouls",
                      "opponent_fouls", "groups", "opening_sha256", "outcome"):
            self.assertEqual(getattr(old, field), getattr(new, field), field)
        self.assertEqual(len(new_game.quality_records), new.actor_shots)
        self.assertEqual(new.reward, match_reward(
            new.outcome, [item["quality"] for item in new_game.quality_records])[0])

    def test_manifest_keeps_both_seats_and_frozen_test_opponent(self) -> None:
        spec = build_spec()
        self.assertEqual(spec.name, SPEC_NAME)
        self.assertEqual(len(spec.tasks), TRAIN_GAMES + TEST_GAMES)
        self.assertEqual(len({task.name for task in spec.tasks}), len(spec.tasks))
        counts = Counter(opponent_for_episode(i, "train")
                         for i in range(0, TRAIN_GAMES, 2))
        self.assertEqual(counts, {"step49": 125, "step150": 125,
                                  "champion": 125, "physics": 125})
        for episode in range(0, TRAIN_GAMES, 2):
            self.assertEqual(opponent_for_episode(episode, "train"),
                             opponent_for_episode(episode + 1, "train"))
        self.assertTrue(all(opponent_for_episode(i, "test") == "step49"
                            for i in range(TEST_GAMES)))
        self.assertTrue(all("league_v9.harness" in task.run_command
                            for task in spec.tasks))
        with self.assertRaises(ValueError):
            build_spec(champion_deployment_id="invalid")

    def test_staged_runtime_imports_guard_and_strategic_reward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v8/guard.py").is_file())
            self.assertTrue((root / "physics_v2/_v8_original_engine.py").is_file())
            self.assertTrue((root / "physics_v6/reward.py").is_file())
            self.assertTrue((root / "league_v9/reward.py").is_file())
            self.assertFalse((root / "league_v8").exists())
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            proc = subprocess.run(
                [sys.executable, "-c",
                 "from league_v9.harness import run; "
                 "from physics_v2.engine import score,simulate; "
                 "print(score.__module__, simulate.__module__)"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(proc.stdout.strip(),
                             "physics_v8.guard physics_v8.guard")


if __name__ == "__main__":
    unittest.main()
