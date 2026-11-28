"""Opt-in inference must replay the training probes without changing the live table."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from play.server import Game, Handler, TruncatedBotShot


def shot(*, angle: float, side: float, top: float, elevation: float,
         intent: str = "safety") -> str:
    value = {
        "intent": intent, "angle_deg": angle, "power": 0.22,
        "side_spin": side, "top_spin": top,
        "elevation_deg": elevation, "cue_x": 0.45, "cue_y": 0.25,
    }
    if intent == "pot":
        value.update(call_ball="10", call_pocket="lc")
    return json.dumps(value)


def bot_game() -> Game:
    game = Game(deployment_id="probe-test-deployment", shot_spec="v3",
                bot_prompt="league-v4", bot_protocol="two-probe")
    game.phase = "regular"
    game.placement = "anywhere"
    game.turn = 1
    game.groups = ["solids", "stripes"]
    game.balls = [
        {"id": "cue", "x": 0.5, "y": 0.4},
        {"id": "2", "x": 0.3, "y": 1.1},
        {"id": "10", "x": 0.7, "y": 1.1},
        {"id": "8", "x": 0.5, "y": 1.5},
    ]
    return game


class FakeTrajectoryClient:
    def __init__(self, responses: list[str], *, on_third=None,
                 finish_reasons: list[str] | None = None):
        self.responses = responses
        self.on_third = on_third
        self.finish_reasons = finish_reasons or ["stop"] * len(responses)
        self.calls = []
        self.completed = []
        self.deployments = self
        self.trajectories = self

    def retrieve(self, deployment_id):
        assert deployment_id == "probe-test-deployment"
        return SimpleNamespace(status="DEPLOYED", test_model_slug="test-probe-model")

    def create(self):
        return SimpleNamespace(tid="probe-test-trajectory")

    def complete(self, tid, *, termination_reason):
        self.completed.append((tid, termination_reason))

    def create_chat_completion(self, deployment_id, **kwargs):
        assert deployment_id == "probe-test-deployment"
        index = len(self.calls)
        self.calls.append(json.loads(json.dumps(kwargs)))
        if index == 2 and self.on_third is not None:
            self.on_third()
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=self.finish_reasons[index],
            message=SimpleNamespace(content=self.responses[index]))])


class TwoProbeInferenceTest(unittest.TestCase):
    def test_full_v3_shot_and_same_training_dialogue_without_live_mutation(self):
        game = bot_game()
        before = json.dumps(game.state(), sort_keys=True)
        responses = [
            shot(angle=30, side=0.12, top=-0.10, elevation=2),
            shot(angle=160, side=-0.20, top=0.15, elevation=4),
            shot(angle=80, side=0.25, top=-0.18, elevation=6, intent="pot"),
        ]
        fake = FakeTrajectoryClient(responses)
        with patch("trajectory.Client", return_value=fake):
            action = game.bot_action(game.task(), probe_state=game.probe_snapshot())

        self.assertEqual(json.dumps(game.state(), sort_keys=True), before)
        self.assertEqual(action["angle_deg"], 80)
        self.assertEqual(action["side_spin"], 0.25)
        self.assertEqual(action["top_spin"], -0.18)
        self.assertEqual(action["elevation_deg"], 6)
        self.assertEqual(action["cue_x"], 0.45)
        self.assertEqual(action["cue_y"], 0.25)
        self.assertEqual(action["call_ball"], "10")
        self.assertEqual(action["call_pocket"], "lc")
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual([len(call["messages"]) for call in fake.calls], [2, 4, 6])
        self.assertIn("Probe 1 of 2", fake.calls[0]["messages"][1]["content"])
        self.assertIn("Your group: stripes; opponent group: solids.",
                      fake.calls[0]["messages"][1]["content"])
        self.assertEqual(fake.calls[1]["messages"][2]["content"], responses[0])
        self.assertIn("Probe 2 of 2", fake.calls[1]["messages"][3]["content"])
        self.assertIn('"successor_balls":', fake.calls[1]["messages"][3]["content"])
        self.assertEqual(fake.calls[2]["messages"][4]["content"], responses[1])
        self.assertIn("Final shot", fake.calls[2]["messages"][5]["content"])
        self.assertTrue(all(call["x_trajectory_id"] == "probe-test-trajectory"
                            and call["temperature"] == 1.0
                            and call["max_tokens"] == 1024 for call in fake.calls))
        self.assertEqual(fake.completed, [("probe-test-trajectory", "ENV_DONE")])

    def test_new_game_during_third_call_discards_probe_final(self):
        game = bot_game()
        started = threading.Event()
        release = threading.Event()
        fake = FakeTrajectoryClient(
            ["{bad json", "{bad json", shot(angle=90, side=0, top=0, elevation=0)],
            on_third=lambda: (started.set(), release.wait(5)))

        class QuietHandler(Handler):
            def log_message(self, *_args):
                pass

        QuietHandler.game = game
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/"
        result = {}

        def run_bot():
            try:
                with urlopen(Request(endpoint + "bot", data=b"{}", method="POST"),
                             timeout=8):
                    result["status"] = 200
            except HTTPError as exc:
                result["status"] = exc.code

        bot_thread = threading.Thread(target=run_bot, daemon=True)
        try:
            with patch("trajectory.Client", return_value=fake):
                bot_thread.start()
                self.assertTrue(started.wait(5), "Third model call never began")
                self.assertEqual(game.state()["history"], [])
                with urlopen(Request(endpoint + "reset", data=b"{}", method="POST"),
                             timeout=2) as response:
                    new_state = json.load(response)
                self.assertEqual(new_state["phase"], "break")
                release.set()
                bot_thread.join(5)
            self.assertFalse(bot_thread.is_alive())
            self.assertEqual(result["status"], 409)
            self.assertEqual(game.state()["history"], [])
            self.assertEqual(fake.completed, [("probe-test-trajectory", "ENV_DONE")])
        finally:
            release.set()
            bot_thread.join(5)
            server.shutdown()
            serving.join(3)
            server.server_close()

    def test_http_bot_plays_only_final_shot_and_returns_animation(self):
        game = bot_game()
        final = shot(angle=70, side=0.18, top=-0.12, elevation=3)
        fake = FakeTrajectoryClient(["{bad json", "{bad json", final])

        class QuietHandler(Handler):
            def log_message(self, *_args):
                pass

        QuietHandler.game = game
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/bot"
        try:
            with patch("trajectory.Client", return_value=fake):
                with urlopen(Request(endpoint, data=b"{}", method="POST"),
                             timeout=8) as response:
                    result = json.load(response)
            self.assertEqual(len(fake.calls), 3)
            self.assertEqual(len(result["history"]), 1)
            self.assertEqual(result["last"]["player"], 1)
            self.assertEqual(result["last"]["action"]["side_spin"], 0.18)
            self.assertEqual(result["last"]["action"]["top_spin"], -0.12)
            self.assertEqual(result["last"]["action"]["elevation_deg"], 3)
            self.assertEqual(result["last"]["action"]["cue_x"], 0.45)
            self.assertEqual(result["last"]["action"]["cue_y"], 0.25)
            self.assertEqual(result["animation"]["player"], 1)
            self.assertGreater(len(result["animation"]["frames"]), 2)
        finally:
            server.shutdown()
            serving.join(3)
            server.server_close()

    def test_default_one_shot_protocol_and_mode_validation(self):
        self.assertEqual(Game().bot_protocol, "one-shot")
        with self.assertRaisesRegex(ValueError, "requires v3"):
            Game(deployment_id="probe-test-deployment", bot_protocol="two-probe")
        with self.assertRaisesRegex(ValueError, "requires a model"):
            Game(shot_spec="v3", bot_prompt="league-v4", bot_protocol="two-probe")

    def test_truncated_probe_is_recorded_as_truncation(self):
        game = bot_game()
        fake = FakeTrajectoryClient(["{}"], finish_reasons=["length"])
        with patch("trajectory.Client", return_value=fake):
            with self.assertRaises(TruncatedBotShot):
                game.bot_action(game.task(), probe_state=game.probe_snapshot())
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.completed, [("probe-test-trajectory", "TRUNCATION")])

    def test_local_model_uses_same_three_turn_dialogue(self):
        requests = []
        responses = ["{bad json", "{bad json",
                     shot(angle=42, side=-0.11, top=0.08, elevation=5)]

        class ModelHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                requests.append(json.loads(self.rfile.read(length)))
                raw = responses[len(requests) - 1]
                body = json.dumps({"choices": [{"finish_reason": "stop",
                                                "message": {"content": raw}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        model_server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
        serving = threading.Thread(target=model_server.serve_forever, daemon=True)
        serving.start()
        try:
            game = Game(
                local_model_url=f"http://127.0.0.1:{model_server.server_port}/v1",
                local_model_name="local-test", shot_spec="v3",
                bot_prompt="league-v4", bot_protocol="two-probe")
            game.phase = "regular"
            game.placement = "anywhere"
            game.turn = 1
            game.groups = ["solids", "stripes"]
            game.balls = [
                {"id": "cue", "x": 0.5, "y": 0.4},
                {"id": "2", "x": 0.3, "y": 1.1},
                {"id": "10", "x": 0.7, "y": 1.1},
                {"id": "8", "x": 0.5, "y": 1.5},
            ]
            action = game.bot_action(game.task(), probe_state=game.probe_snapshot())
            self.assertEqual(action["side_spin"], -0.11)
            self.assertEqual(action["top_spin"], 0.08)
            self.assertEqual(action["elevation_deg"], 5)
            self.assertEqual([len(row["messages"]) for row in requests], [2, 4, 6])
            self.assertTrue(all(row["temperature"] == 1.0 and
                                row["max_tokens"] == 1024 and
                                row["chat_template_kwargs"] == {"enable_thinking": False}
                                for row in requests))
            self.assertIn("Final shot", requests[2]["messages"][-1]["content"])
        finally:
            model_server.shutdown()
            serving.join(3)
            model_server.server_close()


if __name__ == "__main__":
    unittest.main()
