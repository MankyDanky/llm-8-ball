"""The local model adapter must use the same prompt and shot contract as training."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from play.server import Game


class LocalModelHandler(BaseHTTPRequestHandler):
    seen = None
    shot = {
        "angle_deg": 90, "power": 0.9, "side_spin": 0, "top_spin": 0,
        "elevation_deg": 0, "cue_x": 0.4953, "cue_y": 0.37643,
    }

    def do_POST(self):
        self.__class__.seen = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        answer = {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(self.__class__.shot)}}]}
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


class LocalModelTest(unittest.TestCase):
    def test_local_chat_response_becomes_playable_shot(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalModelHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            game = Game(local_model_url=f"http://127.0.0.1:{server.server_port}/v1",
                        local_model_name="downloaded-pool-model")
            action = game.bot_action()
            self.assertEqual(action["angle_deg"], 90)
            self.assertEqual(game.state()["bot_source"], "local")
            self.assertEqual(LocalModelHandler.seen["model"], "downloaded-pool-model")
            self.assertEqual(LocalModelHandler.seen["chat_template_kwargs"],
                             {"enable_thinking": False})
            self.assertIn("Balls (id,x,y", LocalModelHandler.seen["messages"][1]["content"])
            self.assertIn("balls", game.play(json.dumps(action)))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_remote_url_is_rejected_for_local_mode(self):
        with self.assertRaises(ValueError):
            Game(local_model_url="https://example.com/v1", local_model_name="pool")

    def test_v3_local_model_shot_maps_to_playable_game(self):
        class V3Handler(LocalModelHandler):
            shot = LocalModelHandler.shot | {"intent": "break"}

        server = ThreadingHTTPServer(("127.0.0.1", 0), V3Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            game = Game(local_model_url=f"http://127.0.0.1:{server.server_port}/v1",
                        local_model_name="new-pool-model", shot_spec="v3")
            action = game.bot_action()
            self.assertNotIn("intent", action)
            self.assertEqual(action["angle_deg"], 90)
            self.assertIn('"intent":"break"', V3Handler.seen["messages"][1]["content"])
            self.assertEqual(V3Handler.seen["temperature"], 0.0)
            self.assertEqual(V3Handler.seen["top_p"], 1.0)
            self.assertEqual(V3Handler.seen["max_tokens"], 4096)
            self.assertEqual(game.play(json.dumps(action), include_animation=False)["phase"],
                             "regular")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
