"""Regression and parity checks for the isolated Pooltool cushion guard."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pooltool as pt

from league_v8.packaging import stage_runtime
from physics_v2.engine import (
    Action, legal_targets, simulate as original_simulate,
)
from physics_v8.guard import (
    PhysicsStateError, _is_separating_noop, score,
    simulate as guarded_simulate,
)


ROOT = Path(__file__).resolve().parents[1]
REPRO_BALLS = [
    ("cue", 0.03433, 0.10797), ("5", 0.35041, 1.63901),
    ("6", 0.19402, 1.91380), ("7", 0.03146, 0.01219),
    ("8", 0.45865, 1.93610), ("9", 0.00667, 1.93446),
    ("11", 0.03570, 1.98370),
]
REPRO_TASK = {
    "id": 25, "phase": "regular", "placement": "none",
    "group": "stripes",
    "balls": [{"id": name, "x": x, "y": y} for name, x, y in REPRO_BALLS],
}
REPRO_ACTION = {
    "angle_deg": 90.1, "power": 0.08, "side_spin": 0,
    "top_spin": 0.1, "elevation_deg": 0,
    "call_ball": "9", "call_pocket": "lt",
}

# A fixed search continuation reached this legal pre-shot table and Pooltool
# sent the non-pocketed 12-ball more than ten meters beyond the cloth.
RUNAWAY_TASK = {
    "id": 42, "phase": "regular", "placement": "none", "group": "solids",
    "balls": [
        {"id": name, "x": x, "y": y} for name, x, y in [
            ("cue", 0.13133, 0.14227), ("6", 0.36032, 1.82298),
            ("8", 0.51394, 1.86664), ("5", 0.95352, 1.61297),
            ("15", 0.9032, 1.58036), ("12", 0.30944, 1.95264),
            ("14", 0.90349, 1.65915), ("13", 0.26994, 1.8927),
            ("4", 0.33275, 1.89736),
        ]
    ],
}
RUNAWAY_ACTION = {
    "angle_deg": 82.44, "power": 0.59686, "side_spin": 0,
    "top_spin": 0, "elevation_deg": 0,
    "call_ball": "6", "call_pocket": "rc",
}


def signature(system: pt.System) -> list[tuple[str, tuple[str, ...], float]]:
    return [(event.event_type.value, event.ids, event.time)
            for event in system.events]


class GuardedCushionTests(unittest.TestCase):
    def test_pooltool_runaway_is_explicit_and_cannot_corrupt_game_state(self) -> None:
        from play.server import Game

        action = Action.parse(json.dumps(RUNAWAY_ACTION), RUNAWAY_TASK)
        original = original_simulate(RUNAWAY_TASK, action)
        self.assertLess(original.balls["12"].state.rvw[0][0], -10)
        with self.assertRaisesRegex(PhysicsStateError, "non-pocketed ball 12"):
            guarded_simulate(RUNAWAY_TASK, action)
        with self.assertRaises(PhysicsStateError):
            score(RUNAWAY_TASK, action, original)

        game = Game(shot_spec="v3")
        game.balls = [ball.copy() for ball in RUNAWAY_TASK["balls"]]
        game.phase = "regular"
        game.placement = "none"
        game.groups = ["solids", "stripes"]
        game.turn = 0
        before = json.dumps(game.state(), sort_keys=True)
        with self.assertRaises(PhysicsStateError):
            game.play(json.dumps(RUNAWAY_ACTION), include_animation=False)
        self.assertEqual(json.dumps(game.state(), sort_keys=True), before)

    def test_exact_failed_shot_finishes_without_phantom_rail_or_jump(self) -> None:
        action = Action.parse(json.dumps(REPRO_ACTION), REPRO_TASK)
        with self.assertRaises(AssertionError):
            original_simulate(REPRO_TASK, action)

        system = guarded_simulate(REPRO_TASK, action)
        ghosts = [event for event in system.events
                  if _is_separating_noop(event, system)]
        self.assertEqual(len(ghosts), 1)
        self.assertEqual(ghosts[0].ids, ("9", "7"))
        initial = ghosts[0].get_ball("9", initial=True)
        final = ghosts[0].get_ball("9", initial=False)
        np.testing.assert_array_equal(initial.state.rvw, final.state.rvw)
        self.assertEqual(initial.state.s, final.state.s)

        _, details = score(REPRO_TASK, action, system)
        self.assertEqual(details["ignored_separating_cushion_events"], 1)
        self.assertEqual(details["first_hit"], "9")
        self.assertEqual(details["pocketed"], ["11", "9"])
        self.assertTrue(details["called_pot"])
        self.assertFalse(details["foul"])

        repeat = guarded_simulate(REPRO_TASK, action)
        self.assertEqual(signature(system), signature(repeat))
        for name in system.balls:
            np.testing.assert_array_equal(system.balls[name].state.rvw,
                                          repeat.balls[name].state.rvw)
        pt.continuize(system, dt=1 / 30, inplace=True)
        self.assertGreater(len(system.balls["9"].history_cts), 100)
        self.assertEqual(len(system.balls["9"].history_cts),
                         len(system.balls["cue"].history_cts))

    def test_twenty_normal_shots_match_pooltool_bitwise(self) -> None:
        rows = [json.loads(line) for line in
                (ROOT / "physics_v2" / "tasks.jsonl").read_text().splitlines()[:20]]
        self.assertEqual(len(rows), 20)
        for task in rows:
            cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
            if task["phase"] == "break":
                action = Action(90, 0.9, 0, 0, 0, cue["x"], cue["y"])
            else:
                target = next(ball for ball in task["balls"]
                              if ball["id"] in legal_targets(task))
                angle = math.degrees(math.atan2(target["y"] - cue["y"],
                                                target["x"] - cue["x"])) % 360
                place = task["placement"] == "anywhere"
                action = Action(angle, 0.35, 0, 0, 0,
                                cue["x"] if place else None,
                                cue["y"] if place else None,
                                target["id"], "lt")
            with self.subTest(task_id=task["id"]):
                original = original_simulate(task, action)
                guarded = guarded_simulate(task, action)
                self.assertEqual(signature(original), signature(guarded))
                for name in original.balls:
                    np.testing.assert_array_equal(original.balls[name].state.rvw,
                                                  guarded.balls[name].state.rvw)
                    self.assertEqual(original.balls[name].state.s,
                                     guarded.balls[name].state.s)
                self.assertEqual(score(task, action, guarded)[1][
                    "ignored_separating_cushion_events"], 0)

    def test_staged_runtime_routes_game_and_training_imports_to_guard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stage_runtime(directory)
            staged = Path(directory)
            self.assertEqual((staged / "physics_v2" / "_v8_original_engine.py").read_bytes(),
                             (ROOT / "physics_v2" / "engine.py").read_bytes())
            code = (
                "from play.server import Game; import play.server as play; "
                "from physics_v8.guard import simulate; "
                "from physics_v2.engine import simulate as packaged; "
                "assert play.simulate is simulate is packaged; "
                "g=Game(); g.balls=" + repr(REPRO_TASK["balls"]) + "; "
                "g.phase='regular'; g.placement='none'; "
                "g.groups=['stripes','solids']; g.turn=0; "
                "import json; state=g.play(json.dumps(" + repr(REPRO_ACTION) + "), "
                "include_animation=True); "
                "assert state['last']['ignored_separating_cushion_events']==1; "
                "assert len(state['animation']['frames'])>100"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join((directory,
                                                str(staged / "physics_v2")))
            result = subprocess.run([sys.executable, "-c", code], cwd=directory,
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
