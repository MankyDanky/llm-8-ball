"""Local human-versus-bot pool preview using the same action schema as training.

Run: uv run python play/server.py [--deployment-id dep_...]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "physics_v2"))
from engine import Action, RADIUS, TABLE, legal_targets, render_prompt, score, simulate, valid_cue_position  # noqa: E402
from generate import make_break  # noqa: E402


def free_cue_position(balls: list[dict]) -> tuple[float, float]:
    trial = {"placement": "anywhere", "balls": balls}
    for y in (TABLE.l * 0.25, TABLE.l * 0.35, TABLE.l * 0.5, TABLE.l * 0.65):
        for x in (TABLE.w * 0.5, TABLE.w * 0.25, TABLE.w * 0.75):
            if valid_cue_position(trial, x, y):
                return x, y
    raise RuntimeError("No space for cue ball")


class Game:
    def __init__(self, deployment_id: str | None = None):
        self.deployment_id = deployment_id
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.balls = make_break(0, random.Random(812))["balls"]
        self.phase = "break"
        self.placement = "behind_line"
        self.groups = ["open", "open"]
        self.turn = 0
        self.winner = None
        self.message = "Your break. Place the cue ball behind the head line."
        self.last = None

    def task(self) -> dict:
        return {"id": 0, "phase": self.phase, "placement": self.placement,
                "group": self.groups[self.turn], "balls": self.balls}

    def state(self) -> dict:
        task = self.task()
        return {"balls": self.balls, "phase": self.phase, "placement": self.placement,
                "groups": self.groups, "turn": self.turn, "winner": self.winner,
                "message": self.message, "last": self.last,
                "legal_targets": sorted(legal_targets(task)),
                "pockets": {key: [float(p.center[0]), float(p.center[1])] for key, p in TABLE.pockets.items()},
                "width": TABLE.w, "length": TABLE.l, "radius": RADIUS,
                "bot_model": bool(self.deployment_id)}

    def play(self, raw: str) -> dict:
        if self.winner is not None:
            raise ValueError("Game is over")
        task = self.task()
        action = Action.parse(raw, task)
        _, details = score(task, action)
        system = simulate(task, action)
        potted = set(details["pocketed"])
        old_turn = self.turn
        was_break = self.phase == "break"
        if self.phase == "break":
            self.phase = "regular"
            if "8" in potted:
                # This local variant treats an 8 on the break as a rerack.
                self.reset()
                self.message = "8-ball on the break: reracked."
                return self.state()
        if "8" in potted:
            self.winner = old_turn if not details["foul"] else 1 - old_turn
        self.balls = [{"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
                       "y": round(float(ball.state.rvw[0][1]), 5)}
                      for name, ball in system.balls.items() if name not in potted]
        if "cue" in potted:
            x, y = free_cue_position(self.balls)
            self.balls.append({"id": "cue", "x": round(x, 5), "y": round(y, 5)})
        if self.groups[old_turn] == "open" and self.phase == "regular" and not details["foul"]:
            if details["called_pot"] and action.call_ball != "8":
                group = "solids" if int(action.call_ball) < 8 else "stripes"
                self.groups[old_turn] = group
                self.groups[1 - old_turn] = "stripes" if group == "solids" else "solids"
        retained = not details["foul"] and (
            bool(potted - {"cue"}) if was_break else details["called_pot"]
        )
        if self.winner is None and not retained:
            self.turn = 1 - old_turn
        self.placement = "anywhere" if details["foul"] else "none"
        self.last = {"player": old_turn, "action": json.loads(raw), **details}
        who = "You" if old_turn == 0 else "Bot"
        self.message = (f"{who} won." if self.winner is not None else
                        f"{who} fouled; ball in hand." if details["foul"] else
                        f"{who} made the called shot." if retained else
                        f"{who} finished the turn.")
        return self.state()

    def bot_action(self) -> dict:
        task = self.task()
        if self.deployment_id:
            from trajectory import Client
            client = Client()
            deployment = client.deployments.retrieve(self.deployment_id)
            if deployment.status != "DEPLOYED":
                raise RuntimeError("Bot deployment is not ready")
            tid = client.trajectories.create().tid
            try:
                completion = client.deployments.create_chat_completion(
                    self.deployment_id, model=deployment.test_model_slug,
                    messages=[{"role": "user", "content": render_prompt(task)}],
                    x_trajectory_id=tid, disable_thinking=True, max_tokens=320,
                )
                choice = completion.choices[0]
                action = Action.parse(choice.message.content or "", task)
                client.trajectories.complete(tid, termination_reason="ENV_DONE")
                return {key: value for key, value in action.__dict__.items() if value is not None}
            except Exception:
                client.trajectories.complete(tid, termination_reason="ERROR")
                raise
        # Preview opponent until a trained checkpoint is deployed.
        if task["phase"] == "break":
            return {key: value for key, value in
                    Action(90, 0.9, 0, 0, 0, TABLE.w / 2, TABLE.l * 0.19).__dict__.items()
                    if value is not None}
        cue = next(b for b in task["balls"] if b["id"] == "cue")
        candidates = []
        for target in task["balls"]:
            if target["id"] not in legal_targets(task):
                continue
            for pocket_id, pocket in TABLE.pockets.items():
                vx, vy = pocket.center[0] - target["x"], pocket.center[1] - target["y"]
                norm = math.hypot(vx, vy)
                ghost_x = target["x"] - 2 * RADIUS * vx / norm
                ghost_y = target["y"] - 2 * RADIUS * vy / norm
                base = math.degrees(math.atan2(ghost_y - cue["y"], ghost_x - cue["x"])) % 360
                for offset in (-1.5, 0, 1.5):
                    for power in (0.28, 0.5, 0.75):
                        obj = {"angle_deg": (base + offset) % 360, "power": power,
                               "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                               "call_ball": target["id"], "call_pocket": pocket_id}
                        if task["placement"] != "none":
                            obj.update(cue_x=cue["x"], cue_y=cue["y"])
                        try:
                            action = Action.parse(json.dumps(obj), task)
                            reward, _ = score(task, action)
                            candidates.append((reward, obj))
                        except ValueError:
                            pass
        if not candidates:
            raise RuntimeError("No legal bot shot")
        return max(candidates, key=lambda item: item[0])[1]


class Handler(BaseHTTPRequestHandler):
    game: Game

    def send_json(self, code: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            with self.game.lock:
                self.send_json(200, self.game.state())
        elif self.path in {"/", "/index.html"}:
            body = (Path(__file__).with_name("index.html")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 4096:
                raise ValueError("Request too large")
            raw = self.rfile.read(length).decode()
            with self.game.lock:
                if self.path == "/api/reset":
                    self.game.reset()
                    state = self.game.state()
                elif self.path == "/api/shot":
                    if self.game.turn != 0:
                        raise ValueError("It is the bot's turn")
                    state = self.game.play(raw)
                elif self.path == "/api/bot":
                    if self.game.turn != 1:
                        raise ValueError("It is your turn")
                    action = self.game.bot_action()
                    state = self.game.play(json.dumps(action))
                else:
                    self.send_error(404)
                    return
            self.send_json(200, state)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.send_json(400, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deployment-id", default=None)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    Handler.game = Game(args.deployment_id)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
