"""Local packaging, first-break, and native-audit checks for direct matches."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import unittest

from match_cloud_break_v11.openings import (RACKS, SEED_BASE, audit_prior_openings,
                                             verify_openings)
from match_cloud_break_v11.report import summarize_matches
from match_cloud_break_v11_run import (GAME_COUNT, RUNTIME, task,
                                       prepare_runtime)
from play.rack import make_varied_break


def _invalid_first_shot_rows() -> list[tuple[float, dict]]:
    openings = verify_openings()
    rows = []
    for seed in range(SEED_BASE, SEED_BASE + RACKS):
        opening = openings[seed]
        for seat in (0, 1):
            rows.append((0.0, {
                "seed": seed, "actor_seat": seat, "winner": 1 - seat,
                "opening": opening["opening"],
                "rack_sha256": opening["state_sha256"],
                "rack_geometry_sha256": opening["geometry_sha256"],
                "rack_parameters": opening["rack_parameters"],
                "first_attempt_phase": "break", "first_shot_phase": None,
                "break_shooter": None, "break_pocketed": [], "break_foul": None,
                "break_first_hit": None, "break_winner_after": None,
                "ending": "invalid_actor_shot", "invalid": "bad output", "shots": 0,
                "groups": ["open", "open"], "terminal_shot": None,
                "actor_fouls": 0, "qwen_fouls": 0,
                "actor_called_pots": 0, "qwen_called_pots": 0,
            }))
    return rows


class DirectBreakMatchTests(unittest.TestCase):
    def test_unique_frozen_break_racks_and_paired_task_identity(self) -> None:
        rows = verify_openings()
        self.assertEqual(len(rows), RACKS)
        self.assertEqual(len({row["geometry_sha256"] for row in rows.values()}), RACKS)
        audit_prior_openings()
        for seed, row in rows.items():
            self.assertEqual(row["balls"], make_varied_break(seed)["balls"])
            self.assertEqual(row["rack_ids"]["2,1"], "8")
        tasks = [task(seed, seat) for seed in range(SEED_BASE, SEED_BASE + RACKS)
                 for seat in (0, 1)]
        self.assertEqual(len(tasks), GAME_COUNT)
        self.assertEqual({item.split for item in tasks}, {"test"})
        self.assertEqual(len({item.name for item in tasks}), GAME_COUNT)
        for item in tasks:
            self.assertIn("--seed 15000000", item.run_command)
            self.assertIn("--actor-seat ", item.run_command)

    def test_runtime_is_frozen_guarded_gameplay_with_shared_rack_generator(self) -> None:
        self.assertEqual(len(prepare_runtime()), 64)

    def test_native_paired_report_rejects_broken_break_and_winner(self) -> None:
        rows = _invalid_first_shot_rows()
        summary = summarize_matches(rows)
        self.assertEqual((summary["games"], summary["qwen_wins"]), (100, 100))
        self.assertEqual(summary["one_shot_games"], 0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            summarize_matches(rows[:-1])
        with self.assertRaisesRegex(ValueError, "repeated"):
            summarize_matches(rows + [rows[0]])
        altered = copy.deepcopy(rows)
        altered[0][1]["first_attempt_phase"] = "regular"
        with self.assertRaisesRegex(ValueError, "break first"):
            summarize_matches(altered)
        altered = copy.deepcopy(rows)
        altered[0][1]["rack_geometry_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "geometry"):
            summarize_matches(altered)
        altered = copy.deepcopy(rows)
        altered[0][1]["winner"] = 0
        with self.assertRaisesRegex(ValueError, "reward"):
            summarize_matches(altered)

    def test_legal_and_foul_eight_on_break_are_reported(self) -> None:
        rows = _invalid_first_shot_rows()
        for index, foul in ((0, False), (1, True)):
            old = rows[index][1]
            seat = old["actor_seat"]
            old.update({
                "winner": 1 if foul else 0, "ending": "eight_ball",
                "invalid": None, "shots": 1, "first_shot_phase": "break",
                "break_shooter": 0, "break_pocketed": ["8"],
                "break_foul": foul, "break_winner_after": 1 if foul else 0,
                "terminal_shot": {"player": 0, "phase_before": "break",
                                  "foul": foul, "scratch": foul,
                                  "early_eight": False, "called_eight": False,
                                  "first_hit": "1", "pocketed": ["8"]},
            })
            rows[index] = (float(old["winner"] == seat), old)
        summary = summarize_matches(rows)
        self.assertEqual(summary["one_shot_games"], 2)
        self.assertEqual(summary["one_shot_legal_eight_wins"], 1)
        self.assertEqual(sum(summary["eight_on_break"].values()), 2)
        broken = copy.deepcopy(rows)
        broken[0][1]["break_winner_after"] = 1
        with self.assertRaisesRegex(ValueError, "winner"):
            summarize_matches(broken)

    def test_packaged_native_harness_starts_with_break_in_both_seats(self) -> None:
        script = r'''
import json, os
from types import SimpleNamespace as NS
import harness
from physics_v2.engine import TABLE
from play.server import simulate
assert simulate.__module__ == "physics_v8.guard"
shot = json.dumps({"intent":"break","angle_deg":90.0,"power":0.9,
                   "side_spin":0.0,"top_spin":0.0,"elevation_deg":0.0,
                   "cue_x":TABLE.w/2,"cue_y":TABLE.l*0.19})
logged = []
prompts = []
class Trajectories:
    def create(self): return NS(tid="fake")
    def log_reward(self, tid, **kwargs): logged.append(kwargs)
    def complete(self, tid, **kwargs): pass
class ChatCompletions:
    def create(self, **kwargs):
        prompts.append(kwargs["messages"])
        return NS(choices=[NS(finish_reason="stop",message=NS(content=shot))])
class Deployments:
    def retrieve(self, deployment_id):
        return NS(status="DEPLOYED",test_model_slug="fake-qwen")
    def create_chat_completion(self, *args, **kwargs):
        prompts.append(kwargs["messages"])
        return NS(choices=[NS(finish_reason="stop",message=NS(content=shot))])
class FakeClient:
    def __init__(self, api_key=None):
        self.trajectories = Trajectories()
        self.chat = NS(completions=ChatCompletions())
        self.deployments = Deployments()
harness.Client = FakeClient
harness.MAX_SHOTS = 1
for seat in (0, 1):
    harness.run(1500000000, seat)
    summary = json.loads(logged[-1]["explanation"])
    assert summary["first_attempt_phase"] == "break", summary
    assert summary["first_shot_phase"] == "break", summary
    assert summary["break_shooter"] == 0, summary
    assert summary["shots"] == 1, summary
    assert "Phase=break" in prompts[-1][1]["content"]
    assert "cue placement=behind_line" in prompts[-1][1]["content"]
print(json.dumps({"first_breaks":2,"guarded_physics":True}))
'''
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{RUNTIME}:{RUNTIME / 'physics_v2'}"
        env["POOL_MATCH_ORG_KEY"] = "fake"
        env["POOL_BOT_DEPLOYMENT_ID"] = "dpy_fake"
        result = subprocess.run([sys.executable, "-c", script], cwd=RUNTIME,
                                env=env, text=True, capture_output=True,
                                timeout=120, check=True)
        self.assertEqual(json.loads(result.stdout)["first_breaks"], 2)


if __name__ == "__main__":
    unittest.main()
