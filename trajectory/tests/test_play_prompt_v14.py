"""The playable bot can use the exact v4 post-break training observation."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from decision_v10.harness import game_from_state
from diverse_collection_v4.selection import selected_state
from physics_v3.prompt import SYSTEM_PROMPT
from play.server import Game
from prompt_v14 import observation


class PlayPromptV14Tests(unittest.TestCase):
    def test_full_control_prompt_matches_v4_native_training(self) -> None:
        state = selected_state(2, "test")
        reference = game_from_state(state)
        expected = observation(reference, state["shot_index"])
        game = Game(local_model_url="http://127.0.0.1:8080/v1",
                    local_model_name="local-test", shot_spec="v3",
                    bot_prompt="prompt-v14")
        game.balls = [ball.copy() for ball in state["balls"]]
        game.phase = state["phase"]
        game.placement = state["placement"]
        game.groups = list(state["groups"])
        game.turn = state["turn"]
        game.history = [None] * state["shot_index"]
        self.assertEqual(game.bot_user_prompt(), expected)
        self.assertIn("SIDE-SPIN POSITION", expected)

        shot = {"intent": "safety", "angle_deg": 0, "power": .25,
                "side_spin": .55, "top_spin": 0, "elevation_deg": 0}
        reply = json.dumps({"choices": [{"message": {"content": json.dumps(shot)},
                                          "finish_reason": "stop"}]}).encode()
        requests = []

        def fake_urlopen(request, timeout):
            requests.append(request)
            return io.BytesIO(reply)

        with patch("play.server.urlopen", side_effect=fake_urlopen):
            action = game.bot_action()
        self.assertEqual(len(requests), 1)
        body = json.loads(requests[0].data)
        self.assertEqual(body["messages"], [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": expected},
        ])
        self.assertEqual(action["side_spin"], .55)
        self.assertEqual(action["power"], .25)

    def test_v14_requires_full_shot_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires the v3 shot interface"):
            Game(shot_spec="v2", bot_prompt="prompt-v14")


if __name__ == "__main__":
    unittest.main()
