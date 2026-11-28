"""The staged inference and direct-match prompts must equal league training."""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from league_v4.harness import observation
from match_cloud_v6 import harness
from match_cloud_v6.play.server import Game as StagedGame, Handler as StagedHandler
from match_cloud_v6_run import GAME_COUNT, RACK_SEEDS, prepare_runtime, task
from physics_v3.prompt import SYSTEM_PROMPT, render_prompt
from play.server import Game as CurrentGame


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
        self.messages = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.respond))
        self.deployments = SimpleNamespace(
            retrieve=lambda _id: SimpleNamespace(status="DEPLOYED", test_model_slug="qwen"),
            create_chat_completion=self.respond,
        )

    def respond(self, *args, **kwargs):
        self.messages.append(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=SAFE_SHOT))])


class MatchV6PromptTests(unittest.TestCase):
    def test_staged_playable_opt_in_is_exact_training_observation(self):
        game = StagedGame(shot_spec="v3", bot_prompt="league-v4")
        game.phase = "regular"
        game.placement = "none"
        game.turn = 1
        game.groups = ["solids", "stripes"]
        game.balls = harness.load_snapshot(7)["balls"]
        game.history = [{"player": 0}] * 3
        self.assertEqual(game.bot_user_prompt(), observation(game, 3))
        self.assertEqual(game.bot_user_prompt().split("\n", 1)[1], render_prompt(game.task()))
        self.assertIn("Match shot 4; you are player 2.", game.bot_user_prompt())
        self.assertIn("Your group: stripes; opponent group: solids.", game.bot_user_prompt())
        default_game = StagedGame(shot_spec="v3")
        self.assertEqual(default_game.bot_prompt, "shot")
        self.assertEqual(default_game.bot_user_prompt(), render_prompt(default_game.task()))
        with self.assertRaisesRegex(ValueError, "requires the v3 shot interface"):
            StagedGame(bot_prompt="league-v4")
        self.assertEqual(CurrentGame().shot_spec, "v2")

    def test_deployment_receives_exact_opt_in_messages(self):
        game = StagedGame(deployment_id="dpy_test", shot_spec="v3",
                          bot_prompt="league-v4")
        game.phase = "regular"
        game.placement = "none"
        game.turn = 1
        game.groups = ["open", "open"]
        game.balls = harness.load_snapshot(8)["balls"]
        messages = []

        def completion(*_args, **kwargs):
            messages.append(kwargs["messages"])
            choice = SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content=SAFE_SHOT))
            return SimpleNamespace(choices=[choice])

        client = SimpleNamespace(
            deployments=SimpleNamespace(
                retrieve=lambda _id: SimpleNamespace(status="DEPLOYED", test_model_slug="qwen"),
                create_chat_completion=completion),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="test"),
                complete=lambda *_args, **_kwargs: None),
        )
        with patch("trajectory.Client", return_value=client):
            game.bot_action()
        self.assertEqual(messages[0], [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation(game, 0)},
        ])

    def test_paired_runtime_uses_same_prompt_for_actor_and_qwen(self):
        tasks = [task(seed, seat, "dpy_test")
                 for seed in range(RACK_SEEDS) for seat in (0, 1)]
        self.assertEqual(len(tasks), GAME_COUNT)
        self.assertEqual(len({item.name for item in tasks}), GAME_COUNT)
        for seed in range(RACK_SEEDS):
            pair = tasks[2 * seed:2 * seed + 2]
            self.assertEqual({item.run_command for item in pair}, {
                f"python -u /app/harness.py --seed {seed} --actor-seat 0",
                f"python -u /app/harness.py --seed {seed} --actor-seat 1",
            })
        self.assertEqual(len({harness.load_snapshot(seed)["state_sha256"]
                              for seed in range(RACK_SEEDS)}), RACK_SEEDS)
        snapshot = harness.load_snapshot(0)
        reference = CurrentGame()
        reference.balls = snapshot["balls"]
        reference.phase = "regular"
        reference.placement = "none"
        reference.groups = ["open", "open"]
        reference.turn = 0
        expected = observation(reference, 0)
        reference.play(SAFE_SHOT, include_animation=False)
        expected_second = observation(reference, 1)
        self.assertEqual(reference.turn, 1)
        for seat in (0, 1):
            actor = FakeClient("actor")
            qwen = FakeClient("qwen")
            with (patch.object(harness, "Client", side_effect=lambda **kwargs:
                               qwen if kwargs.get("api_key") else actor),
                  patch.object(harness, "MAX_SHOTS", 2),
                  patch.dict(os.environ, {"POOL_BOT_DEPLOYMENT_ID": "dpy_test",
                                          "POOL_MATCH_ORG_KEY": "test"})):
                harness.run(0, seat)
            first = (actor if seat == 0 else qwen).messages[0]
            self.assertEqual(first, [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": expected},
            ])
            second = (qwen if seat == 0 else actor).messages[0]
            self.assertEqual(second, [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": expected_second},
            ])
            self.assertEqual(actor.trajectories.endings, [("actor", "ENV_DONE")])
            self.assertEqual(qwen.trajectories.endings, [("qwen", "ENV_DONE")])
            summary = json.loads(actor.trajectories.rewards[0][1]["explanation"])
            self.assertEqual(summary["snapshot_sha256"], snapshot["state_sha256"])
            self.assertEqual(summary["actor_seat"], seat)

    def test_http_bot_prompt_is_snapshotted_before_concurrent_new_game(self):
        started = threading.Event()
        release = threading.Event()
        captured = {}

        class BlockingGame(StagedGame):
            def bot_action(self, task=None, *, user_prompt=None):
                captured["prompt"] = user_prompt
                captured["task"] = task
                started.set()
                release.wait(5)
                return {}

        class QuietHandler(StagedHandler):
            def log_message(self, *_args):
                pass

        game = BlockingGame(shot_spec="v3", bot_prompt="league-v4")
        game.balls = harness.load_snapshot(9)["balls"]
        game.phase = "regular"
        game.placement = "none"
        game.groups = ["solids", "stripes"]
        game.turn = 1
        game.history = [{"player": 0}]
        expected = observation(game, 1)
        QuietHandler.game = game
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/"
        result = {}

        def request_bot():
            try:
                with urlopen(Request(endpoint + "bot", data=b"{}", method="POST"), timeout=5):
                    result["status"] = 200
            except HTTPError as exc:
                result["status"] = exc.code

        waiting = threading.Thread(target=request_bot, daemon=True)
        try:
            waiting.start()
            self.assertTrue(started.wait(2))
            with urlopen(Request(endpoint + "reset", data=b"{}", method="POST"), timeout=2):
                pass
            release.set()
            waiting.join(3)
            self.assertEqual(result.get("status"), 409)
            self.assertEqual(captured["prompt"], expected)
            self.assertEqual(captured["task"]["group"], "stripes")
        finally:
            release.set()
            waiting.join(3)
            server.shutdown()
            serving.join(3)
            server.server_close()

    def test_runtime_is_frozen(self):
        self.assertEqual(len(prepare_runtime()), 64)


if __name__ == "__main__":
    unittest.main()
