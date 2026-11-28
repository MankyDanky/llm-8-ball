"""The playable bot can use the exact public v13 training observation."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from diverse_collection_v1.dataset import load_state
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game
from prompt_v13 import observation


class PlayPromptV13Tests(unittest.TestCase):
    def test_full_control_training_prompt_is_available_at_inference(self) -> None:
        state = load_state(1, "test")
        game = Game(local_model_url="http://127.0.0.1:8080/v1",
                    local_model_name="local-test", shot_spec="v3",
                    bot_prompt="prompt-v13")
        game.balls = [ball.copy() for ball in state["balls"]]
        game.phase = state["phase"]
        game.placement = state["placement"]
        game.groups = list(state["groups"])
        game.turn = state["turn"]
        game.history = [None] * state["shot_index"]
        expected = observation(game, state["shot_index"])
        self.assertEqual(game.bot_user_prompt(), expected)
        self.assertIn("side_spin", expected)
        self.assertIn("SAFETY", expected)

        shot = {"intent": "safety", "angle_deg": 0, "power": .25,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0}
        reply = json.dumps({"choices": [{"message": {"content": json.dumps(shot)},
                                          "finish_reason": "stop"}]}).encode()
        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request, timeout))
            return io.BytesIO(reply)

        with patch("play.server.urlopen", side_effect=fake_urlopen):
            action = game.bot_action()
        self.assertEqual(len(requests), 1)
        body = json.loads(requests[0][0].data)
        self.assertEqual(body["messages"], [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": expected},
        ])
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(action["angle_deg"], 0)
        self.assertEqual(action["power"], .25)

    def test_v13_requires_full_shot_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires the v3 shot interface"):
            Game(shot_spec="v2", bot_prompt="prompt-v13")


if __name__ == "__main__":
    unittest.main()
