"""Integrity checks for frozen post-break full-game comparisons."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from match_cloud_v4 import harness
from match_cloud_v4.snapshots import generate_snapshot, verify_snapshots
from match_cloud_v4_run import RACK_SEEDS, summarize_matches, task
from physics_v2.engine import validate_task


SAFE_SHOT = json.dumps({
    "intent": "safety", "angle_deg": 90, "power": 0.5,
    "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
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
    def __init__(self, tid):
        self.trajectories = FakeTrajectories(tid)
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.respond))
        self.deployments = SimpleNamespace(
            retrieve=lambda _: SimpleNamespace(status="DEPLOYED", test_model_slug="qwen"),
            create_chat_completion=self.respond,
        )

    def respond(self, *args, **kwargs):
        self.prompts.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=SAFE_SHOT))])


class PostBreakMatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshots = verify_snapshots()

    def test_openings_are_distinct_valid_simulated_break_outcomes(self):
        self.assertEqual(len(self.snapshots), 50)
        self.assertEqual(len({item["state_sha256"] for item in self.snapshots}), 50)
        for item in self.snapshots:
            self.assertIn("8", {ball["id"] for ball in item["balls"]})
            self.assertNotIn("8", item["break_pocketed"])
            self.assertNotIn("cue", item["break_pocketed"])
            validate_task({"phase": "regular", "placement": "none",
                           "group": "open", "balls": item["balls"]})
        for seed in (0, 1, 25, 49):
            self.assertEqual(generate_snapshot(seed), self.snapshots[seed])

    def test_each_snapshot_is_used_identically_in_both_seat_orders(self):
        tasks = [task(seed, seat, "dpy_test")
                 for seed in range(RACK_SEEDS) for seat in (0, 1)]
        self.assertEqual(len(tasks), 100)
        self.assertEqual(len({item.name for item in tasks}), 100)
        self.assertEqual({item.split for item in tasks}, {"test"})
        for seed in (0, 25, 49):
            self.assertEqual(harness.load_snapshot(seed), self.snapshots[seed])

    def test_real_simulation_runs_from_regular_phase_in_both_seats(self):
        for seat in (0, 1):
            actor = FakeClient("actor")
            qwen = FakeClient("qwen")
            with (patch.object(harness, "Client", side_effect=lambda **kwargs:
                               qwen if kwargs.get("api_key") else actor),
                  patch.object(harness, "MAX_SHOTS", 1),
                  patch.dict(os.environ, {"POOL_BOT_DEPLOYMENT_ID": "dpy_test",
                                          "POOL_MATCH_ORG_KEY": "test"})):
                harness.run(0, seat)
            self.assertEqual(actor.trajectories.endings, [("actor", "ENV_DONE")])
            self.assertEqual(qwen.trajectories.endings, [("qwen", "ENV_DONE")])
            summary = json.loads(actor.trajectories.rewards[0][1]["explanation"])
            self.assertEqual(summary["opening"], "neutral_post_break_v4")
            self.assertEqual(summary["snapshot_sha256"], self.snapshots[0]["state_sha256"])
            self.assertEqual(summary["shots"], 1)
            self.assertEqual(summary["actor_seat"], seat)
            prompt = (actor.prompts or qwen.prompts)[0][1]["content"]
            self.assertIn("Phase=regular", prompt)
            self.assertIn("your group=open", prompt)

    def test_report_rejects_wrong_opening_and_one_shot_legal_win(self):
        rows = []
        for seed in range(RACK_SEEDS):
            for seat in (0, 1):
                rows.append((1.0, {
                    "seed": seed, "actor_seat": seat, "winner": seat,
                    "opening": "neutral_post_break_v4",
                    "snapshot_sha256": self.snapshots[seed]["state_sha256"],
                    "ending": "eight_ball", "shots": 15,
                    "groups": ["solids", "stripes"],
                    "terminal_shot": {"player": seat, "foul": False,
                                      "scratch": False, "early_eight": False},
                    "actor_fouls": 0, "qwen_fouls": 0,
                    "actor_called_pots": 7, "qwen_called_pots": 0,
                }))
        self.assertEqual(summarize_matches(rows)["actor_wins"], 100)
        with self.assertRaisesRegex(ValueError, "Wrong frozen post-break state"):
            summarize_matches([(rows[0][0], rows[0][1] | {"snapshot_sha256": "wrong"})] + rows[1:])
        with self.assertRaisesRegex(ValueError, "one-shot 8"):
            summarize_matches([(rows[0][0], rows[0][1] | {"shots": 1})] + rows[1:])


if __name__ == "__main__":
    unittest.main()
