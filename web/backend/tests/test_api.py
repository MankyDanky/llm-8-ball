"""Offline API checks. Bot calls are always replaced with a local stub."""

from __future__ import annotations

import json
import sys
import types

from fastapi.testclient import TestClient

from main import app
from play.server import Game, free_cue_position
from session import InvalidSession, decode_session, encode_session


DEPLOYMENT = "dpy_ebf8889f6adb47908d434f812cc0a6de"


def _break_action(state: dict) -> dict:
    cue = next(ball for ball in state["balls"] if ball["id"] == "cue")
    return {"angle_deg": 90, "power": 0, "side_spin": 0, "top_spin": 0,
            "elevation_deg": 0, "cue_x": cue["x"], "cue_y": cue["y"]}


def _regular_action() -> dict:
    return {"angle_deg": 90, "power": 0, "side_spin": 0, "top_spin": 0,
            "elevation_deg": 0}


def _without_session(state: dict) -> dict:
    return {key: value for key, value in state.items() if key != "session"}


def test_reset_and_shot_match_game_transition(monkeypatch):
    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    with TestClient(app) as client:
        reset = client.post("/api/reset", json={"rack_seed": 42})
        assert reset.status_code == 200, reset.text
        first = reset.json()
        expected = Game(DEPLOYMENT, rack_seed=42)
        assert _without_session(first) == expected.state()
        assert decode_session(first["session"]).snapshot == json.loads(
            json.dumps(expected.snapshot())
        )

        action = _break_action(first)
        shot = client.post("/api/shot", json={"session": first["session"],
                                              "action": action})
        assert shot.status_code == 200, shot.text
        expected_state = expected.play(json.dumps(action))
        assert _without_session(shot.json()) == expected_state
        assert "animation" not in decode_session(shot.json()["session"]).snapshot


def test_independent_games_and_multishot_round_trip(monkeypatch):
    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    monkeypatch.setenv("TRAJECTORY_API_KEY", "unit-test-placeholder")
    calls = []

    def fake_prompt(self, task):
        assert task == self.task()
        return "stubbed public observation"

    def fake_bot(self, task, *, user_prompt):
        calls.append((task["phase"], user_prompt))
        return _regular_action()

    monkeypatch.setattr(Game, "bot_user_prompt", fake_prompt)
    monkeypatch.setattr(Game, "bot_action", fake_bot)

    with TestClient(app) as client:
        game_a = client.post("/api/reset", json={"rack_seed": 42}).json()
        game_b = client.post("/api/reset", json={"rack_seed": 43}).json()
        assert game_a["balls"] != game_b["balls"]
        assert game_a["session"] != game_b["session"]

        after_human = client.post("/api/shot", json={
            "session": game_a["session"], "action": _break_action(game_a),
        })
        assert after_human.status_code == 200, after_human.text
        assert after_human.json()["turn"] == 1
        after_bot = client.post("/api/bot", json={"session": after_human.json()["session"]})
        assert after_bot.status_code == 200, after_bot.text
        assert after_bot.json()["turn"] == 0
        assert len(after_bot.json()["history"]) == 2
        assert calls == [("regular", "stubbed public observation")]

        next_action = _regular_action()
        if after_bot.json()["placement"] != "none":
            x, y = free_cue_position(after_bot.json()["balls"])
            next_action.update(cue_x=x, cue_y=y)
        again = client.post("/api/shot", json={
            "session": after_bot.json()["session"], "action": next_action,
        })
        assert again.status_code == 200, again.text
        assert len(again.json()["history"]) == 3
        assert decode_session(again.json()["session"]).snapshot["revision"] == 4

        untouched = decode_session(game_b["session"]).snapshot
        assert untouched["rack_seed"] == 43
        assert untouched["history"] == []


def test_tamper_bad_seed_and_access_code(monkeypatch):
    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    with TestClient(app) as client:
        assert client.post("/api/reset", json={"rack_seed": None}).status_code == 400
        reset = client.post("/api/reset", json={"rack_seed": 42}).json()
        token = reset["session"]
        tampered = token[:20] + ("A" if token[20] != "A" else "B") + token[21:]
        response = client.post("/api/shot", json={
            "session": tampered, "action": _break_action(reset),
        })
        assert response.status_code == 400
        assert "session" in response.json()["error"].lower()

    monkeypatch.setenv("GAME_ACCESS_CODE", "private-test-code")
    with TestClient(app) as client:
        assert client.post("/api/reset", json={}).status_code == 401
        approved = client.post("/api/reset", json={},
                               headers={"X-Game-Access-Code": "private-test-code"})
        assert approved.status_code == 200
        bad_token = client.post("/api/bot", json={"session": "bad"},
                                headers={"X-Game-Access-Code": "private-test-code"})
        assert bad_token.status_code == 400


def test_bot_uses_deployed_v3_completion_without_network(monkeypatch):
    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    monkeypatch.setenv("TRAJECTORY_API_KEY", "unit-test-placeholder")
    records = {"completions": [], "endings": []}

    class Deployments:
        def retrieve(self, deployment_id):
            assert deployment_id == DEPLOYMENT
            return types.SimpleNamespace(status="DEPLOYED", test_model_slug="test-v19")

        def create_chat_completion(self, deployment_id, **kwargs):
            assert deployment_id == DEPLOYMENT
            records["completions"].append(kwargs)
            reply = {**_regular_action(), "intent": "safety", **records["cue_placement"]}
            choice = types.SimpleNamespace(
                finish_reason="stop", message=types.SimpleNamespace(content=json.dumps(reply)))
            return types.SimpleNamespace(choices=[choice])

    class Trajectories:
        def create(self):
            return types.SimpleNamespace(tid="offline-trajectory")

        def complete(self, tid, *, termination_reason):
            records["endings"].append((tid, termination_reason))

    class FakeClient:
        def __init__(self):
            self.deployments = Deployments()
            self.trajectories = Trajectories()

    fake_module = types.ModuleType("trajectory")
    fake_module.Client = FakeClient
    monkeypatch.setitem(sys.modules, "trajectory", fake_module)
    monkeypatch.setattr(Game, "bot_user_prompt", lambda self, task: "public v14 prompt")

    with TestClient(app) as client:
        reset = client.post("/api/reset", json={"rack_seed": 42}).json()
        human = client.post("/api/shot", json={
            "session": reset["session"], "action": _break_action(reset),
        }).json()
        assert human["turn"] == 1
        x, y = free_cue_position(human["balls"])
        records["cue_placement"] = {"cue_x": x, "cue_y": y}
        bot = client.post("/api/bot", json={"session": human["session"]})
        assert bot.status_code == 200, bot.text
        assert bot.json()["last"]["player"] == 1

    call = records["completions"][0]
    assert call["model"] == "test-v19"
    assert call["messages"][1] == {"role": "user", "content": "public v14 prompt"}
    assert call["x_trajectory_id"] == "offline-trajectory"
    assert call["disable_thinking"] is True
    assert call["temperature"] == 0.0
    assert call["top_p"] == 1.0
    assert call["max_tokens"] == 4096
    assert records["endings"] == [("offline-trajectory", "ENV_DONE")]


def test_production_requires_secret_and_access_setting(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("POOL_SESSION_SECRET", raising=False)
    monkeypatch.delenv("GAME_ACCESS_CODE", raising=False)
    monkeypatch.delenv("PUBLIC_GAME", raising=False)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 503
        assert client.post("/api/reset", json={}).status_code == 503

    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 503
        assert client.post("/api/reset", json={}).status_code == 503

    monkeypatch.setenv("PUBLIC_GAME", "1")
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.post("/api/reset", json={}).status_code == 200


def test_session_expiry_and_size_bounds(monkeypatch):
    monkeypatch.setenv("POOL_SESSION_SECRET", "offline-tests-use-this-long-secret-12345")
    game = Game(DEPLOYMENT, rack_seed=9)
    try:
        decode_session(encode_session(game.snapshot(), expires_at=1))
        assert False, "expired session was accepted"
    except InvalidSession:
        pass
    oversized = game.snapshot()
    oversized["history"] = [{}] * 161
    oversized["revision"] = 162
    oversized["last"] = {}
    try:
        encode_session(oversized)
        assert False, "oversized history was accepted"
    except InvalidSession:
        pass
