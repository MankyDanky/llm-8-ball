"""Parity checks for the local compact full-control observation candidate."""

from __future__ import annotations

import copy
import json
import unittest

from physics_v2.engine import RADIUS, TABLE, legal_targets
from physics_v3.planner import build_hints
from physics_v3.schema import parse_shot
from play.server import Game
from prompt_v14.advisory import render_advice
from prompt_v15 import SYSTEM_PROMPT, observation, render_public_state


def _game(group: str, *, placement: str = "none",
          last_eight: bool = False) -> Game:
    game = Game(shot_spec="v3", bot_prompt="league-v4")
    game.phase = "regular"
    game.placement = placement
    game.turn = 1
    game.groups = (["open", "open"] if group == "open" else
                   ["stripes", "solids"] if group == "solids" else
                   ["solids", "stripes"])
    game.balls = [
        {"id": "cue", "x": 0.34, "y": 0.42},
        {"id": "8", "x": 0.59, "y": 1.32},
        {"id": "9", "x": 0.76, "y": 1.02},
    ]
    if not last_eight:
        game.balls.append({"id": "1", "x": 0.46, "y": 0.88})
    return game


class CompactPromptParityTests(unittest.TestCase):
    def test_every_phase_exposes_and_accepts_full_v3_action(self) -> None:
        cases = [
            Game(shot_spec="v3", bot_prompt="league-v4"),
            _game("open"), _game("solids"), _game("stripes"),
            _game("solids", last_eight=True),
            _game("stripes", placement="anywhere"),
        ]
        for game in cases:
            with self.subTest(phase=game.phase, group=game.task()["group"],
                              placement=game.placement):
                task = game.task()
                prompt = observation(game, 3, max_simulations=0)
                shot = {"intent": "break" if game.phase == "break" else "pot",
                        "angle_deg": -450.5, "power": 0.7,
                        "side_spin": 0.3, "top_spin": -0.4,
                        "elevation_deg": 12.5}
                for field in ("angle_deg", "power", "side_spin", "top_spin",
                              "elevation_deg"):
                    self.assertIn('"' + field + '":n', prompt)
                if game.placement != "none":
                    self.assertIn('"cue_x":n,"cue_y":n', prompt)
                    shot.update(cue_x=0.34, cue_y=0.42)
                else:
                    self.assertNotIn('"cue_x":n', prompt)
                if game.phase == "regular":
                    shot.update(call_ball=sorted(legal_targets(task), key=int)[0],
                                call_pocket="lt")
                    self.assertIn('"intent":"safety"', prompt)
                    self.assertIn('"call_ball":"id"', prompt)
                    safety = {k: v for k, v in shot.items()
                              if k not in {"call_ball", "call_pocket"}}
                    safety["intent"] = "safety"
                    self.assertEqual(parse_shot(json.dumps(safety), task).intent,
                                     "safety")
                else:
                    self.assertNotIn('"call_ball"', prompt)
                    self.assertIn("first contact unrestricted", prompt)
                self.assertEqual(parse_shot(json.dumps(shot), task).intent,
                                 shot["intent"])
                self.assertIn("side_spin²+top_spin²<=0.9025", prompt)
                self.assertIn("does not jump balls", prompt)
                self.assertIn("ball in hand", SYSTEM_PROMPT)

    def test_public_state_groups_geometry_and_exact_placement_bounds(self) -> None:
        for group, expected in (("open", "remaining solids=1, stripes=1"),
                                ("solids", "you=solids (1 left)"),
                                ("stripes", "you=stripes (1 left)")):
            game = _game(group, placement="anywhere")
            prompt = observation(game, 7, max_simulations=0)
            self.assertIn("Shot 8; player 2", prompt)
            self.assertIn(expected, prompt)
            self.assertIn("cue=", prompt)
            self.assertIn("8=(0.59,1.32)", prompt)
            for name, pocket in TABLE.pockets.items():
                self.assertIn(f"{name}=({pocket.center[0]:.3f},"
                              f"{pocket.center[1]:.3f})", prompt)
            self.assertIn(f"{RADIUS:.6f}<x<{TABLE.w-RADIUS:.6f}", prompt)
            self.assertIn(f"{RADIUS:.6f}<y<{TABLE.l-RADIUS:.6f}", prompt)
            self.assertIn(f">= {2*RADIUS+0.001:.6f} m", prompt)
            self.assertIn("then a ball must hit a rail", prompt)
            self.assertIn("or an object ball must pot", prompt)
            self.assertIn("pocketing the 8 in another pocket", prompt)
        break_game = Game(shot_spec="v3", bot_prompt="league-v4")
        self.assertIn(f"cue_y<{TABLE.l/4:.4f} m",
                      observation(break_game, 0, max_simulations=0))
        last = _game("solids", last_eight=True)
        self.assertIn("target IDs=8.", observation(last, 9, max_simulations=0))

    def test_all_current_geometry_hints_are_retained_with_cautions(self) -> None:
        game = _game("open")
        task = game.task()
        hints = build_hints(task, limit=12)
        prompt = render_public_state(task, 1, game.groups, game.turn)
        rows = [line for line in prompt.splitlines()
                if any(line.startswith(f"{hint['ball']}/{hint['pocket']} ")
                       for hint in hints)]
        self.assertEqual(len(rows), len(hints))
        for row, hint in zip(rows, hints):
            self.assertTrue(row.startswith(f"{hint['ball']}/{hint['pocket']} "))
            self.assertIn(f"{hint['ghost_angle_deg']:.2f} "
                          f"{hint['cut_deg']:.1f} "
                          f"{hint['cue_distance']:.3f} "
                          f"{hint['object_distance']:.3f}", row)
            self.assertIn("ghost=in" if hint["ghost_reachable"]
                          else "ghost=out", row)
            self.assertEqual("cut>90" in row, hint["cut_deg"] > 90)
            for blocker in (*hint["cue_blockers"], *hint["object_blockers"]):
                self.assertIn(blocker, row)
        self.assertIn("Hints do not limit your shot", prompt)

    def test_v14_checked_advice_is_preserved_and_private_fields_ignored(self) -> None:
        game = _game("solids")
        game.private_witness = {"angle_deg": 999}
        task = game.task()
        state = copy.deepcopy(task)
        state.update(secret_best_shot="private", state_sha256="private")
        self.assertEqual(
            render_public_state(task, 4, game.groups, game.turn),
            render_public_state(state, 4, game.groups, game.turn),
        )
        prompt = observation(game, 4, max_simulations=4)
        self.assertTrue(prompt.endswith(render_advice(task, max_simulations=4)))
        self.assertNotIn("private_witness", prompt)
        self.assertNotIn("secret_best_shot", prompt)
        self.assertNotIn("state_sha256", prompt)


if __name__ == "__main__":
    unittest.main()
