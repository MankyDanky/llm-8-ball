"""The playable game must stay resettable during slow model inference."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from physics_v2.engine import load_task, validate_task
from play.server import Game, Handler, InvalidBotShot


class ResetDuringBotTest(unittest.TestCase):
    def test_called_pot_and_wrong_pocket_change_turn_symmetrically(self):
        base = load_task(2)
        shot = {"angle_deg": 114.57008465493118, "power": 0.25,
                "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                "call_ball": "1", "call_pocket": "lc"}
        for shooter in (0, 1):
            for called_pocket, kept_turn in (("lc", True), ("lb", False)):
                with self.subTest(shooter=shooter, called_pocket=called_pocket):
                    game = Game(shot_spec="v3", bot_prompt="league-v4")
                    game.balls = [ball.copy() for ball in base["balls"]]
                    game.phase = "regular"
                    game.placement = "none"
                    game.turn = shooter
                    result = game.play(json.dumps({**shot, "call_pocket": called_pocket}),
                                       include_animation=False)
                    last = result["last"]
                    self.assertEqual(last["pocket_events"], [("1", "lc")])
                    self.assertFalse(last["foul"])
                    self.assertEqual(last["foul_reasons"], [])
                    self.assertEqual(last["called_pot"], kept_turn)
                    self.assertEqual(result["turn"], shooter if kept_turn else 1 - shooter)
                    self.assertIn("shooter goes again" if kept_turn else "opponent shoots",
                                  last["turn_reason"])
                    self.assertIn("middle-left pocket", last["turn_reason"])
                    self.assertEqual(result["groups"],
                                     (["solids", "stripes"] if shooter == 0 else
                                      ["stripes", "solids"]) if kept_turn else
                                     ["open", "open"])
                    if not kept_turn:
                        self.assertIn("bottom-left pocket", last["turn_reason"])
                        self.assertIn("fell into the middle-left pocket",
                                      result["message"])

    def test_break_scratch_and_illegal_break_explain_ball_in_hand(self):
        for angle, reason in ((89.9, "cue ball scratched"),
                              (270, "illegal break")):
            with self.subTest(angle=angle):
                game = Game(shot_spec="v3", bot_prompt="league-v4")
                game.reset(rack_seed=2694591179459376)
                cue = next(ball for ball in game.balls if ball["id"] == "cue")
                result = game.play(json.dumps({"angle_deg": angle,
                                               "power": 1.0 if angle == 89.9 else 0.0,
                                               "side_spin": 0, "top_spin": 0,
                                               "elevation_deg": 0,
                                               "cue_x": cue["x"], "cue_y": cue["y"]}),
                                   include_animation=False)
                self.assertTrue(result["last"]["foul"])
                self.assertEqual(result["turn"], 1)
                self.assertEqual(result["placement"], "anywhere")
                self.assertTrue(any(reason in item for item in
                                    result["last"]["foul_reasons"]))
                self.assertIn(reason, result["message"])
                self.assertIn("ball in hand", result["last"]["turn_reason"])

    def test_replay_seed_reproduces_a_legal_rack_and_new_seed_changes_geometry(self):
        game = Game(shot_spec="v3", bot_prompt="league-v4")
        racks = []
        for seed in (101, 102, 103):
            game.reset(rack_seed=seed)
            state = game.state()
            self.assertEqual(state["rack_seed"], seed)
            self.assertEqual(state["phase"], "break")
            self.assertEqual(state["groups"], ["open", "open"])
            validate_task(game.task())
            racks.append(state["balls"])
        self.assertEqual(len({tuple(sorted((ball["x"], ball["y"])
                                           for ball in balls if ball["id"] != "cue"))
                              for balls in racks}), 3)
        game.reset(rack_seed=101)
        self.assertEqual(game.state()["balls"], racks[0])
        old_revision = game.revision
        with self.assertRaisesRegex(ValueError, "rack_seed"):
            game.reset(rack_seed=True)
        self.assertEqual(game.revision, old_revision)
        self.assertEqual(game.state()["rack_seed"], 101)

        # The full-break holdout must use exactly the same initial balls as
        # the playable New Game endpoint when given its recorded seed.
        from break_gate_v11.openings import TEST_SEED_BASE, load_opening

        for seed in (TEST_SEED_BASE, TEST_SEED_BASE + 50, TEST_SEED_BASE + 99):
            game.reset(rack_seed=seed)
            self.assertEqual(game.state()["balls"], load_opening(seed)["balls"])

    def test_reset_api_replays_the_recorded_rack_seed(self):
        game = Game()

        class TestHandler(Handler):
            def log_message(self, *_args):
                pass

        TestHandler.game = game
        server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/reset"
        try:
            with urlopen(Request(endpoint, data=b'{"rack_seed":12345}', method="POST")) as response:
                first = json.load(response)
            self.assertEqual(first["rack_seed"], 12345)
            with urlopen(Request(endpoint, data=b'{"rack_seed":12345}', method="POST")) as response:
                replay = json.load(response)
            self.assertEqual(replay["balls"], first["balls"])
            with self.assertRaises(HTTPError) as caught:
                urlopen(Request(endpoint, data=b'{"rack_seed":true}', method="POST"))
            self.assertEqual(caught.exception.code, 400)
            self.assertEqual(game.state()["balls"], first["balls"])
        finally:
            server.shutdown()
            serving.join(3)
            server.server_close()

    def test_group_assignment_bot_targets_and_eight_ball_winner_agree(self):
        base = load_task(2)
        pot_one = {"angle_deg": 114.57008465493118, "power": 0.25,
                   "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                   "call_ball": "1", "call_pocket": "lc"}
        game = Game(shot_spec="v3", bot_prompt="league-v4")
        game.balls = [ball.copy() for ball in base["balls"]]
        game.phase = "regular"
        game.placement = "none"
        assigned = game.play(json.dumps(pot_one), include_animation=False)
        self.assertEqual(assigned["groups"], ["solids", "stripes"])
        self.assertEqual(assigned["legal_targets_by_player"], [["8"], ["12", "14"]])
        game.turn = 1
        self.assertEqual(game.state()["legal_targets"], ["12", "14"])
        prompt = game.bot_user_prompt()
        self.assertIn("Your group: stripes; opponent group: solids.", prompt)
        self.assertIn("legal first contacts=12,14", prompt)

        eight = {**pot_one, "call_ball": "8"}
        for remaining_solid, winner, reason in (
            (False, 0, "You legally pocketed the 8."),
            (True, 1, "You pocketed the 8 before it was legal."),
        ):
            with self.subTest(remaining_solid=remaining_solid):
                ending = Game(shot_spec="v3", bot_prompt="league-v4")
                ending.balls = [ball.copy() for ball in base["balls"]
                                if ball["id"] != "8"]
                ending.phase = "regular"
                ending.placement = "none"
                ending.groups = ["solids", "stripes"]
                for ball in ending.balls:
                    if ball["id"] == "1":
                        ball["id"] = "8"
                    elif remaining_solid and ball["id"] == "12":
                        ball["id"] = "2"
                result = ending.play(json.dumps(eight), include_animation=False)
                self.assertEqual(result["winner"], winner)
                self.assertEqual(result["last"]["winner_after"], winner)
                self.assertEqual(result["message"], reason)
                self.assertEqual(result["last"]["foul"], remaining_solid)
                self.assertEqual(any("8-ball was pocketed before it was legal" in item
                                     for item in result["last"]["foul_reasons"]),
                                 remaining_solid)
                self.assertEqual(result["groups"], ["solids", "stripes"])

        wrong_pocket = Game(shot_spec="v3", bot_prompt="league-v4")
        wrong_pocket.phase = "regular"
        wrong_pocket.placement = "none"
        wrong_pocket.groups = ["solids", "stripes"]
        wrong_pocket.balls = [ball.copy() for ball in base["balls"]
                              if ball["id"] != "8"]
        next(ball for ball in wrong_pocket.balls if ball["id"] == "1")["id"] = "8"
        result = wrong_pocket.play(json.dumps({**eight, "call_pocket": "lb"}),
                                   include_animation=False)
        self.assertEqual(result["winner"], 1)
        self.assertEqual(result["last"]["pocket_events"], [("8", "lc")])
        self.assertIn("8-ball went into an uncalled or wrong pocket",
                      result["last"]["foul_reasons"])
        self.assertEqual(result["message"],
                         "You pocketed the 8 in the middle-left pocket instead of the "
                         "called bottom-left pocket.")

    def test_reset_is_prompt_and_discards_a_stale_bot_shot(self):
        game = Game(shot_spec="v3")
        game.phase = "regular"
        game.placement = "none"
        game.turn = 1
        game.groups = ["solids", "stripes"]
        started = threading.Event()
        release = threading.Event()
        bot_result = {}

        def slow_bot(task):
            bot_result["group_seen"] = task["group"]
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test bot timed out")
            return {"angle_deg": 90, "power": 0.5, "side_spin": 0,
                    "top_spin": 0, "elevation_deg": 0}

        game.bot_action = slow_bot

        class TestHandler(Handler):
            pass

        TestHandler.game = game
        server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/api/"

        def bot_request():
            try:
                with urlopen(Request(endpoint + "bot", data=b"{}", method="POST"), timeout=6):
                    bot_result["status"] = 200
            except HTTPError as exc:
                bot_result["status"] = exc.code

        bot_thread = threading.Thread(target=bot_request, daemon=True)
        try:
            bot_thread.start()
            self.assertTrue(started.wait(2), "Bot inference never started")
            # This request must finish before the blocked model is released.
            with urlopen(Request(endpoint + "reset", data=b"{}", method="POST"), timeout=2) as response:
                reset_state = json.load(response)
            self.assertEqual(reset_state["phase"], "break")
            self.assertEqual(reset_state["groups"], ["open", "open"])
            self.assertEqual(reset_state["history"], [])
            self.assertEqual(bot_result["group_seen"], "stripes")
            release.set()
            bot_thread.join(3)
            self.assertFalse(bot_thread.is_alive())
            self.assertEqual(bot_result["status"], 409)
            self.assertEqual(game.state()["history"], [])
        finally:
            release.set()
            bot_thread.join(3)
            server.shutdown()
            serving.join(3)
            server.server_close()

    def test_invalid_or_truncated_bot_reply_forfeits_with_visible_result(self):
        bad_call = json.dumps({
            "intent": "pot", "angle_deg": 90, "power": 0.5,
            "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
            "call_ball": "2", "call_pocket": "lc",
        })
        for finish_reason, expected in (("stop", "legal target"),
                                        ("length", "truncated")):
            with self.subTest(finish_reason=finish_reason):
                class ModelHandler(BaseHTTPRequestHandler):
                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        answer = {"choices": [{"finish_reason": finish_reason,
                                               "message": {"content": bad_call}}]}
                        body = json.dumps(answer).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def log_message(self, *_args):
                        pass

                model_server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
                model_thread = threading.Thread(target=model_server.serve_forever, daemon=True)
                model_thread.start()
                game = Game(local_model_url=f"http://127.0.0.1:{model_server.server_port}/v1",
                            local_model_name="test-bot", shot_spec="v3")
                game.phase = "regular"
                game.placement = "none"
                game.turn = 1
                game.groups = ["solids", "stripes"]
                game.balls = [
                    {"id": "cue", "x": 0.5, "y": 0.4},
                    {"id": "2", "x": 0.3, "y": 1.1},
                    {"id": "10", "x": 0.7, "y": 1.1},
                    {"id": "8", "x": 0.5, "y": 1.5},
                ]

                class TestHandler(Handler):
                    def log_message(self, *_args):
                        pass

                TestHandler.game = game
                server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
                serving = threading.Thread(target=server.serve_forever, daemon=True)
                serving.start()
                endpoint = f"http://127.0.0.1:{server.server_port}/api/"
                try:
                    with urlopen(Request(endpoint + "bot", data=b"{}", method="POST"), timeout=5) as response:
                        result = json.load(response)
                    self.assertEqual(result["winner"], 0)
                    self.assertEqual(result["groups"], ["solids", "stripes"])
                    self.assertIn("Bot forfeited", result["message"])
                    self.assertIn(expected, result["message"])
                    self.assertEqual(len(result["history"]), 1)
                    self.assertEqual(result["last"]["player"], 1)
                    self.assertEqual(result["last"]["winner_after"], 0)
                    self.assertIn(expected, result["last"]["forfeit"])
                    self.assertNotIn("animation", result)
                    with urlopen(Request(endpoint + "reset", data=b"{}", method="POST"), timeout=5) as response:
                        new_game = json.load(response)
                    self.assertIsNone(new_game["winner"])
                    self.assertEqual(new_game["history"], [])
                finally:
                    server.shutdown()
                    serving.join(3)
                    server.server_close()
                    model_server.shutdown()
                    model_thread.join(3)
                    model_server.server_close()

    def test_trajectory_deployment_invalid_shot_is_a_bot_forfeit(self):
        game = Game(deployment_id="test-deployment", shot_spec="v3")
        game.phase = "regular"
        game.placement = "none"
        game.turn = 1
        game.groups = ["solids", "stripes"]
        game.balls = [
            {"id": "cue", "x": 0.5, "y": 0.4},
            {"id": "2", "x": 0.3, "y": 1.1},
            {"id": "10", "x": 0.7, "y": 1.1},
            {"id": "8", "x": 0.5, "y": 1.5},
        ]
        wrong_group_shot = json.dumps({
            "intent": "pot", "angle_deg": 90, "power": 0.5,
            "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
            "call_ball": "2", "call_pocket": "lc",
        })
        completed = []
        generation_kwargs = []

        class Deployments:
            def retrieve(self, _id):
                return SimpleNamespace(status="DEPLOYED", test_model_slug="test")

            def create_chat_completion(self, *_args, **_kwargs):
                generation_kwargs.append(_kwargs)
                choice = SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=wrong_group_shot),
                )
                return SimpleNamespace(choices=[choice])

        trajectories = SimpleNamespace(
            create=lambda: SimpleNamespace(tid="test-trajectory"),
            complete=lambda _tid, termination_reason: completed.append(termination_reason),
        )
        client = SimpleNamespace(deployments=Deployments(), trajectories=trajectories)
        with patch("trajectory.Client", return_value=client):
            with self.assertRaisesRegex(InvalidBotShot, "legal target") as caught:
                game.bot_action(game.task())
        self.assertEqual(completed, ["ENV_DONE"])
        self.assertEqual(generation_kwargs[0]["temperature"], 0.0)
        self.assertEqual(generation_kwargs[0]["top_p"], 1.0)
        self.assertEqual(generation_kwargs[0]["max_tokens"], 4096)
        result = game.forfeit_bot(str(caught.exception))
        self.assertEqual(result["winner"], 0)
        self.assertEqual(result["history"][-1]["player"], 1)


if __name__ == "__main__":
    unittest.main()
