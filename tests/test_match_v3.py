"""Offline integrity checks for paired, full-control cloud matches."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from match_cloud_v3 import harness
import match_cloud_v3_run as launcher
from match_cloud_v3_run import GAME_COUNT, RACK_SEEDS, summarize_matches, task
from physics_v2.engine import TABLE


BREAK = json.dumps({
    "intent": "break", "angle_deg": 90, "power": 0.85,
    "side_spin": 0.2, "top_spin": -0.1, "elevation_deg": 2,
    "cue_x": TABLE.w / 2, "cue_y": TABLE.l * 0.19,
})


class FakeTrajectories:
    def __init__(self, tid):
        self.tid = tid
        self.rewards = []
        self.endings = []

    def create(self):
        return SimpleNamespace(tid=self.tid)

    def log_reward(self, tid, **kwargs):
        self.rewards.append((tid, kwargs))

    def complete(self, tid, **kwargs):
        self.endings.append((tid, kwargs["termination_reason"]))


class FakeClient:
    def __init__(self, tid, reply=BREAK, finish_reason="stop"):
        self.trajectories = FakeTrajectories(tid)
        self.reply = reply
        self.finish_reason = finish_reason
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._respond))
        self.deployments = SimpleNamespace(
            retrieve=lambda deployment_id: SimpleNamespace(
                status="DEPLOYED", test_model_slug="trained-qwen"),
            create_chat_completion=self._respond,
        )

    def _respond(self, *args, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=self.finish_reason,
            message=SimpleNamespace(content=self.reply),
        )])


class MatchV3Tests(unittest.TestCase):
    def run_fake(self, actor_seat=0, *, actor_reply=BREAK, qwen_reply=BREAK,
                 actor_finish="stop", qwen_finish="stop", max_shots=1):
        actor = FakeClient("actor", actor_reply, actor_finish)
        qwen = FakeClient("qwen", qwen_reply, qwen_finish)

        def client_factory(*args, **kwargs):
            return qwen if kwargs.get("api_key") else actor

        with (patch.object(harness, "Client", side_effect=client_factory),
              patch.object(harness, "MAX_SHOTS", max_shots),
              patch.dict(os.environ, {"POOL_BOT_DEPLOYMENT_ID": "dpy_test",
                                      "POOL_MATCH_ORG_KEY": "test"})):
            harness.run(0, actor_seat)
        return actor, qwen

    def test_paired_racks_have_deterministic_distinct_seats(self):
        tasks = [task(seed, seat, "dpy_test")
                 for seed in range(RACK_SEEDS) for seat in (0, 1)]
        self.assertEqual(len(tasks), GAME_COUNT)
        self.assertEqual(len({item.name for item in tasks}), GAME_COUNT)
        self.assertEqual(len({item.run_command for item in tasks}), GAME_COUNT)
        self.assertEqual({item.split for item in tasks}, {"test"})

    def test_actual_pooltool_break_is_scored_for_both_seats(self):
        for seat in (0, 1):
            actor, qwen = self.run_fake(actor_seat=seat)
            self.assertEqual(actor.trajectories.endings, [("actor", "ENV_DONE")])
            self.assertEqual(qwen.trajectories.endings, [("qwen", "ENV_DONE")])
            self.assertEqual(actor.trajectories.rewards[0][1]["value"], 0.5)
            summary = json.loads(actor.trajectories.rewards[0][1]["explanation"])
            self.assertEqual(summary["ending"], "shot_limit")
            self.assertEqual(summary["shots"], 1)
            self.assertEqual(summary["actor_seat"], seat)

    def test_invalid_shot_is_forfeit_by_the_player_who_sent_it(self):
        actor, _ = self.run_fake(actor_reply='{"angle_deg":90,"side":1}')
        self.assertEqual(actor.trajectories.rewards[0][1]["value"], 0.0)
        actor, _ = self.run_fake(actor_seat=1, qwen_reply='{"angle_deg":90,"side":1}')
        self.assertEqual(actor.trajectories.rewards[0][1]["value"], 1.0)

    def test_truncated_turn_is_ungraded_and_has_correct_ending(self):
        for seat, which, expected in ((0, "actor", "TRUNCATION"),
                                      (1, "qwen", "ERROR")):
            actor = FakeClient("actor", finish_reason="length" if which == "actor" else "stop")
            qwen = FakeClient("qwen", finish_reason="length" if which == "qwen" else "stop")
            with (patch.object(harness, "Client", side_effect=lambda **kwargs:
                               qwen if kwargs.get("api_key") else actor),
                  patch.dict(os.environ, {"POOL_BOT_DEPLOYMENT_ID": "dpy_test",
                                          "POOL_MATCH_ORG_KEY": "test"})):
                harness.run(0, seat)
            self.assertEqual(actor.trajectories.rewards, [])
            self.assertEqual(actor.trajectories.endings, [("actor", expected)])

    def test_report_requires_all_paired_games_and_checks_winner(self):
        rows = []
        for seed in range(RACK_SEEDS):
            for seat in (0, 1):
                winner = seat if seed % 2 == 0 else 1 - seat
                rows.append((float(winner == seat), {
                    "seed": seed, "actor_seat": seat, "winner": winner,
                    "ending": "eight_ball", "shots": 12, "groups": ["solids", "stripes"],
                    "terminal_shot": {"player": winner, "foul": False,
                                      "scratch": False, "early_eight": False},
                    "actor_fouls": 1, "qwen_fouls": 2,
                    "actor_called_pots": 3, "qwen_called_pots": 4,
                }))
        report = summarize_matches(rows)
        self.assertEqual((report["actor_wins"], report["qwen_wins"]), (50, 50))
        self.assertEqual(report["paired_rack_outcomes"],
                         {"actor_sweep": 25, "qwen_sweep": 25})
        self.assertEqual(report["actor_match_score"], 0.5)
        self.assertEqual(report["terminal_eight_outcomes"],
                         {"actor_legal_eight": 50, "qwen_legal_eight": 50})
        with self.assertRaisesRegex(ValueError, "Missing 1 paired matches"):
            summarize_matches(rows[:-1])
        with self.assertRaisesRegex(ValueError, "repeated match identity"):
            summarize_matches(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "disagrees with winner"):
            summarize_matches([(0.0, rows[0][1])] + rows[1:])
        scratched = rows[0][1] | {"terminal_shot": {
            "player": 1, "foul": True, "scratch": True, "early_eight": True}}
        foul_report = summarize_matches([(1.0, scratched)] + rows[1:])
        self.assertEqual(foul_report["terminal_eight_outcomes"]["qwen_scratch_on_eight"], 1)
        self.assertEqual(foul_report["terminal_eight_outcomes"]["qwen_early_eight_and_scratch"], 1)
        with self.assertRaisesRegex(ValueError, "Terminal 8-ball foul disagrees"):
            summarize_matches([(1.0, rows[0][1] | {"terminal_shot": {
                "player": 0, "foul": True, "scratch": False,
                "early_eight": True}})] + rows[1:])

    def test_new_deployment_invalidates_old_uploaded_benchmark_and_evals(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(launcher, "STATE", Path(directory) / "state.json"):
                launcher.save(deployment_id="dpy_old", bench_id="bm_old",
                              bench_deployment_id="dpy_old",
                              claude_eval_id="evr_old", gpt_eval_id="evr_old_gpt")
                launcher.save(deployment_id="dpy_new", diagnostic_id="bmd_new")
                state = launcher.state()
                self.assertNotIn("bench_id", state)
                self.assertNotIn("bench_deployment_id", state)
                self.assertNotIn("claude_eval_id", state)
                self.assertNotIn("gpt_eval_id", state)
                self.assertEqual(state["diagnostic_id"], "bmd_new")

    def test_launcher_rejects_wrong_trajectory_organization(self):
        wrong = SimpleNamespace(organizations=SimpleNamespace(
            retrieve_current=lambda: {"organization_key": "wrong-org"}))
        with (patch.object(launcher, "Client", return_value=wrong),
              patch.object(sys, "argv", ["match_cloud_v3_run.py", "status"])):
            with self.assertRaisesRegex(RuntimeError, "Expected Trajectory organization"):
                launcher.main()


if __name__ == "__main__":
    unittest.main()
