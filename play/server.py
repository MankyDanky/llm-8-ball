"""Local human-versus-bot pool preview using the same action schema as training.

Run: uv run python play/server.py [--deployment-id dpy_...]
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pooltool as pt
from pooltool.constants import pocketed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "physics_v2"))
from engine import Action, RADIUS, SYSTEM_PROMPT, TABLE, legal_targets, render_prompt, score, simulate, valid_cue_position  # noqa: E402
from generate import make_break  # noqa: E402

# Older staged league runtimes copy this server without physics_v8. The live
# checkout includes the guard and selects it for both game and preview shots.
if (ROOT / "physics_v8" / "guard.py").is_file():
    from physics_v8.guard import score, simulate  # noqa: E402,F811

POCKET_NAMES = {
    "lb": "bottom-left pocket", "lc": "middle-left pocket", "lt": "top-left pocket",
    "rb": "bottom-right pocket", "rc": "middle-right pocket", "rt": "top-right pocket",
}


def free_cue_position(balls: list[dict]) -> tuple[float, float]:
    trial = {"placement": "anywhere", "balls": balls}
    for y in (TABLE.l * 0.25, TABLE.l * 0.35, TABLE.l * 0.5, TABLE.l * 0.65):
        for x in (TABLE.w * 0.5, TABLE.w * 0.25, TABLE.w * 0.75):
            if valid_cue_position(trial, x, y):
                return x, y
    # A legal table can have balls on all twelve preferred spots. Search the
    # cloth from the center out before declaring that no placement exists.
    rows = sorted(range(1, 40), key=lambda row: abs(row / 40 - 0.5))
    columns = sorted(range(1, 20), key=lambda column: abs(column / 20 - 0.5))
    for row in rows:
        y = TABLE.l * row / 40
        for column in columns:
            x = TABLE.w * column / 20
            if valid_cue_position(trial, x, y):
                return x, y
    raise RuntimeError("No space for cue ball")


def shot_animation(system: pt.System, player: int, action: Action) -> dict:
    """Sample the simulated ball paths for browser playback."""
    pt.continuize(system, dt=1 / 30, inplace=True)
    histories = [(name, ball.history_cts) for name, ball in system.balls.items()]
    frames = []
    for index in range(len(histories[0][1])):
        t = histories[0][1][index].t
        balls = []
        for name, history in histories:
            state = history[index]
            if state.s != pocketed:
                balls.append([name, round(float(state.rvw[0][0]), 5),
                              round(float(state.rvw[0][1]), 5)])
        frames.append([round(float(t), 4), balls])
    return {
        "player": player,
        "duration": round(float(system.events[-1].time), 4),
        "action": {key: value for key, value in action.__dict__.items() if value is not None},
        "frames": frames,
    }


class InvalidBotShot(ValueError):
    """The model answered, but did not supply a complete legal shot."""


class TruncatedBotShot(InvalidBotShot):
    """The model's answer hit its token cap before a complete shot."""


class Game:
    def __init__(self, deployment_id: str | None = None,
                 local_model_url: str | None = None, local_model_name: str | None = None,
                 shot_spec: str = "v2", bot_prompt: str = "shot",
                 bot_protocol: str = "one-shot"):
        if shot_spec not in {"v2", "v3"}:
            raise ValueError("shot_spec must be v2 or v3")
        if bot_prompt not in {"shot", "league-v4", "prompt-v13", "prompt-v14"}:
            raise ValueError("bot_prompt must be shot, league-v4, prompt-v13, or prompt-v14")
        if bot_prompt in {"league-v4", "prompt-v13", "prompt-v14"} and shot_spec != "v3":
            raise ValueError(f"{bot_prompt} requires the v3 shot interface")
        if bot_protocol not in {"one-shot", "two-probe"}:
            raise ValueError("bot_protocol must be one-shot or two-probe")
        if bot_protocol == "two-probe" and (shot_spec != "v3" or
                                             bot_prompt != "league-v4"):
            raise ValueError("two-probe requires v3 shots and the league-v4 observation")
        if bot_protocol == "two-probe" and not (deployment_id or local_model_url):
            raise ValueError("two-probe requires a model deployment or local model")
        if deployment_id and local_model_url:
            raise ValueError("Choose either a Trajectory deployment or a local model server")
        if local_model_url:
            parsed = urlparse(local_model_url)
            if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError("Local model URL must use HTTP on this computer")
            if not local_model_name:
                raise ValueError("--local-model-name is required with --local-model-url")
        self.deployment_id = deployment_id
        self.local_model_url = local_model_url.rstrip("/") if local_model_url else None
        self.local_model_name = local_model_name
        self.shot_spec = shot_spec
        self.bot_prompt = bot_prompt
        self.bot_protocol = bot_protocol
        self.lock = threading.Lock()
        self.revision = 0
        self.reset(initial=True)

    def reset(self, initial: bool = False, *, rack_seed: int | None = None) -> None:
        """Start a legal, physically varied rack; an explicit seed replays it."""
        from play.rack import make_varied_break

        if rack_seed is not None and (isinstance(rack_seed, bool) or
                                     not isinstance(rack_seed, int) or
                                     not 0 <= rack_seed <= 2**53 - 1):
            raise ValueError("rack_seed must be a nonnegative safe integer")
        seed = secrets.randbits(52) if rack_seed is None else rack_seed
        rack = make_varied_break(seed)
        self.revision += 1
        self.rack_seed = seed
        self.balls = rack["balls"]
        self.phase = "break"
        self.placement = "behind_line"
        self.groups = ["open", "open"]
        self.turn = 0
        self.winner = None
        self.message = ("" if initial else "New game started. ") + \
            "Your break. Place the cue ball behind the head line."
        self.last = None
        self.history = []

    def task(self, player: int | None = None) -> dict:
        player = self.turn if player is None else player
        return {"id": 0, "phase": self.phase, "placement": self.placement,
                "group": self.groups[player], "balls": self.balls}

    def state(self) -> dict:
        task = self.task()
        return {"balls": self.balls, "rack_seed": self.rack_seed,
                "phase": self.phase, "placement": self.placement,
                "groups": self.groups, "turn": self.turn, "winner": self.winner,
                "message": self.message, "last": self.last, "history": self.history,
                "legal_targets": sorted(legal_targets(task), key=int),
                "legal_targets_by_player": [sorted(legal_targets(self.task(player)), key=int)
                                            for player in (0, 1)],
                "pockets": {key: [float(p.center[0]), float(p.center[1])] for key, p in TABLE.pockets.items()},
                "width": TABLE.w, "length": TABLE.l, "radius": RADIUS,
                "bot_model": bool(self.deployment_id or self.local_model_url),
                "bot_source": "local" if self.local_model_url else
                              "trajectory" if self.deployment_id else "preview"}

    def play(self, raw: str, *, include_animation: bool = True) -> dict:
        if self.winner is not None:
            raise ValueError("Game is over")
        task = self.task()
        action = Action.parse(raw, task)
        system = simulate(task, action)
        _, details = score(task, action, system)
        animation = shot_animation(system, self.turn, action) if include_animation else None
        potted = set(details["pocketed"])
        old_turn = self.turn
        was_break = self.phase == "break"
        if self.phase == "break":
            self.phase = "regular"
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
        legal_before = legal_targets(task)
        pocket_events = [tuple(event) for event in details["pocket_events"]]
        foul_reasons = []
        if details["foul"]:
            if details["scratch"]:
                foul_reasons.append("cue ball scratched")
            if was_break:
                # A scratch alone explains a break foul. Without one, the scorer's
                # only other break foul is a dry break with fewer than four
                # distinct object balls reaching rails.
                if not details["scratch"] and not (potted - {"cue"}):
                    foul_reasons.append("illegal break: no object ball was pocketed "
                                        "and fewer than four reached a rail")
            else:
                first_hit = details["first_hit"]
                if first_hit is None:
                    foul_reasons.append("cue ball missed every object ball")
                elif first_hit not in legal_before:
                    foul_reasons.append(f"hit {first_hit} first; legal first contacts "
                                        f"were {', '.join(sorted(legal_before, key=int))}")
                if (first_hit is not None and not details["rail_after_contact"]
                        and not (potted - {"cue"})):
                    foul_reasons.append("no object ball was pocketed and no ball "
                                        "reached a rail after first contact")
                if "8" in potted:
                    if "8" not in legal_before:
                        foul_reasons.append("8-ball was pocketed before it was legal")
                    elif ("8", action.call_pocket) not in pocket_events:
                        foul_reasons.append("8-ball went into an uncalled or wrong pocket")
            if not foul_reasons:
                foul_reasons.append("shot violated the current game rules")
        if self.winner is not None:
            turn_reason = ("8-ball was pocketed legally; shooter wins" if not details["foul"]
                           else "8-ball was pocketed on a foul; opponent wins")
        elif details["foul"]:
            turn_reason = "foul; opponent shoots with ball in hand"
        elif retained:
            turn_reason = ("object ball pocketed on the break; shooter goes again" if was_break
                           else f"called ball {action.call_ball} into the "
                                f"{POCKET_NAMES[action.call_pocket]}; "
                                "shooter goes again")
        elif was_break:
            turn_reason = "legal break without a pot; opponent shoots"
        elif action.call_ball is None or action.call_pocket is None:
            turn_reason = "no ball and pocket called; opponent shoots"
        else:
            actual_pockets = [pocket for ball, pocket in pocket_events
                              if ball == action.call_ball]
            if actual_pockets:
                turn_reason = (f"called ball {action.call_ball} for the "
                               f"{POCKET_NAMES[action.call_pocket]}, but it fell into the "
                               f"{POCKET_NAMES[actual_pockets[0]]}; opponent shoots")
            else:
                turn_reason = (f"missed the call: ball {action.call_ball} did not enter "
                               f"the {POCKET_NAMES[action.call_pocket]}; "
                               "opponent shoots")
        if self.winner is None and not retained:
            self.turn = 1 - old_turn
        self.placement = "anywhere" if details["foul"] else "none"
        self.last = {"player": old_turn, "phase_before": task["phase"],
                     "group_before": task["group"],
                     "legal_targets_before": sorted(legal_targets(task), key=int),
                     "action": {key: value for key, value in action.__dict__.items()
                                if value is not None}, "turn_after": self.turn,
                     "winner_after": self.winner, **details,
                     "foul_reasons": foul_reasons, "turn_reason": turn_reason}
        self.history.append(self.last)
        who = "You" if old_turn == 0 else "Bot"
        if self.winner is not None:
            if details["scratch"]:
                self.message = f"{who} scratched while pocketing the 8."
            elif details["foul"] and "8" not in legal_targets(task):
                self.message = f"{who} pocketed the 8 before it was legal."
            elif "8-ball went into an uncalled or wrong pocket" in foul_reasons:
                actual_pocket = next(pocket for ball, pocket in pocket_events if ball == "8")
                if action.call_pocket is None:
                    self.message = (f"{who} pocketed the 8 in the "
                                    f"{POCKET_NAMES[actual_pocket]} without calling a pocket.")
                else:
                    self.message = (f"{who} pocketed the 8 in the "
                                    f"{POCKET_NAMES[actual_pocket]} instead of the called "
                                    f"{POCKET_NAMES[action.call_pocket]}.")
            elif details["foul"]:
                self.message = f"{who} fouled while pocketing the 8."
            else:
                self.message = f"{who} legally pocketed the 8."
        else:
            if details["foul"]:
                self.message = (f"{who} fouled: {'; '.join(foul_reasons)}. "
                                "Opponent has ball in hand.")
            elif retained and was_break:
                self.message = f"{who} pocketed a ball on the break and shoots again."
            elif retained:
                self.message = f"{who}: {turn_reason}."
            else:
                self.message = f"{who}: {turn_reason}."
        self.revision += 1
        return self.state() | ({"animation": animation} if include_animation else {})

    def forfeit_bot(self, reason: str) -> dict:
        """End a playable game when the bot supplied no usable shot."""
        if self.winner is not None or self.turn != 1:
            raise ValueError("The bot cannot forfeit outside its turn")
        task = self.task()
        self.winner = 0
        self.message = f"Bot forfeited: {reason}."
        self.last = {
            "player": 1, "phase_before": task["phase"],
            "group_before": task["group"],
            "legal_targets_before": sorted(legal_targets(task), key=int),
            "action": {}, "turn_after": self.turn, "winner_after": self.winner,
            "forfeit": reason, "first_hit": None, "pocketed": [],
            "foul": False, "scratch": False, "called_pot": False,
        }
        self.history.append(self.last)
        self.revision += 1
        return self.state()

    def bot_user_prompt(self, task: dict | None = None) -> str:
        """Build the selected inference observation from one game state.

        The league and advisory options call their training observation functions. The
        HTTP handler captures its result while holding the game lock, so a
        concurrent New Game cannot change the text sent to the deployment.
        """
        task = self.task() if task is None else task
        if self.bot_prompt in {"league-v4", "prompt-v13", "prompt-v14"}:
            if task != self.task():
                raise ValueError("Bot prompt task differs from the current game state")
            if self.bot_prompt == "prompt-v13":
                from prompt_v13 import observation
            elif self.bot_prompt == "prompt-v14":
                from prompt_v14 import observation
            else:
                from league_v4.harness import observation
            return observation(self, len(self.history))
        if self.shot_spec == "v3":
            from physics_v3.prompt import render_prompt as v3_render
            return v3_render(task)
        return render_prompt(task)

    def probe_snapshot(self) -> dict:
        """Copy the precise pre-shot state before releasing the HTTP game lock."""
        from decision_v10.dataset import state_fingerprint

        state = {
            "balls": [ball.copy() for ball in self.balls],
            "phase": self.phase,
            "placement": self.placement,
            "groups": list(self.groups),
            "turn": self.turn,
            "rack_seed": self.rack_seed,
            "shot_index": len(self.history),
        }
        state["state_sha256"] = state_fingerprint(state)
        return state

    def _bot_action_two_probe(self, task: dict, probe_state: dict) -> dict:
        """Use the training protocol's two guarded previews and final v3 shot."""
        from decision_v12.probe import ProbeSession
        from physics_v3.schema import parse_shot

        session = ProbeSession(probe_state)
        if session.original.task() != task:
            raise ValueError("Probe snapshot differs from the requested bot turn")

        client = None
        tid = None
        deployment = None
        if self.deployment_id:
            from trajectory import Client

            client = Client()
            deployment = client.deployments.retrieve(self.deployment_id)
            if deployment.status != "DEPLOYED":
                raise RuntimeError("Bot deployment is not ready")
            tid = client.trajectories.create().tid

        def model_reply(messages: list[dict[str, str]]) -> str:
            if self.local_model_url:
                body = {
                    "model": self.local_model_name,
                    "messages": messages,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                request = Request(
                    self.local_model_url + "/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urlopen(request, timeout=180) as response:
                        result = json.load(response)
                except (HTTPError, URLError, TimeoutError) as exc:
                    raise RuntimeError(f"Local model request failed: {exc}") from exc
                try:
                    choice = result["choices"][0]
                    raw = choice["message"]["content"]
                    finish_reason = choice.get("finish_reason")
                except (KeyError, IndexError, TypeError) as exc:
                    raise InvalidBotShot("invalid chat response") from exc
            else:
                completion = client.deployments.create_chat_completion(
                    self.deployment_id,
                    model=deployment.test_model_slug,
                    messages=messages,
                    x_trajectory_id=tid,
                    disable_thinking=True,
                    temperature=1.0,
                    top_p=1.0,
                    max_tokens=1024,
                )
                try:
                    choice = completion.choices[0]
                    raw = choice.message.content
                    finish_reason = choice.finish_reason
                except (AttributeError, IndexError, KeyError, TypeError) as exc:
                    raise InvalidBotShot("invalid chat response") from exc
            if finish_reason in {"length", "max_tokens"}:
                raise TruncatedBotShot("model response was truncated")
            if finish_reason not in (None, "stop") or not isinstance(raw, str):
                raise InvalidBotShot("invalid chat response")
            return raw

        try:
            messages = session.initial_messages()
            for _ in range(2):
                raw = model_reply(messages)
                feedback = session.probe(raw)
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content":
                                 session.next_user_message(feedback)})
            final_raw = model_reply(messages)
            try:
                action = parse_shot(final_raw, task).action
            except (ValueError, KeyError, TypeError) as exc:
                raise InvalidBotShot(f"invalid shot ({exc})") from exc
            if tid is not None:
                client.trajectories.complete(tid, termination_reason="ENV_DONE")
            return {key: value for key, value in action.__dict__.items()
                    if value is not None}
        except InvalidBotShot as exc:
            if tid is not None:
                reason = ("TRUNCATION" if isinstance(exc, TruncatedBotShot)
                          else "ENV_DONE")
                client.trajectories.complete(tid, termination_reason=reason)
            raise
        except Exception:
            if tid is not None:
                client.trajectories.complete(tid, termination_reason="ERROR")
            raise

    def bot_action(self, task: dict | None = None, *, user_prompt: str | None = None,
                   probe_state: dict | None = None) -> dict:
        task = self.task() if task is None else task
        if self.bot_protocol == "two-probe":
            if user_prompt is not None:
                raise ValueError("two-probe builds its dialogue from the snapshot")
            return self._bot_action_two_probe(
                task, self.probe_snapshot() if probe_state is None else probe_state)
        if self.shot_spec == "v3":
            from physics_v3.prompt import SYSTEM_PROMPT as v3_system
            from physics_v3.schema import parse_shot
            messages = [{"role": "system", "content": v3_system},
                        {"role": "user", "content": user_prompt if user_prompt is not None
                         else self.bot_user_prompt(task)}]

            def decode(raw: str) -> Action:
                return parse_shot(raw, task).action
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt if user_prompt is not None
                         else self.bot_user_prompt(task)}]

            def decode(raw: str) -> Action:
                return Action.parse(raw, task)

        def decode_reply(raw: str, finish_reason: str | None) -> Action:
            if finish_reason in {"length", "max_tokens"}:
                raise InvalidBotShot("model response was truncated")
            if not isinstance(raw, str):
                raise InvalidBotShot("invalid chat response")
            try:
                return decode(raw)
            except (ValueError, KeyError, TypeError) as exc:
                raise InvalidBotShot(f"invalid shot ({exc})") from exc

        if self.local_model_url:
            body = {
                "model": self.local_model_name,
                "messages": messages,
                "temperature": 0.0 if self.shot_spec == "v3" else 1.0,
                "top_p": 1.0,
                "max_tokens": 4096 if self.shot_spec == "v3" else 320,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            request = Request(
                self.local_model_url + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=180) as response:
                    result = json.load(response)
            except (HTTPError, URLError, TimeoutError) as exc:
                raise RuntimeError(f"Local model request failed: {exc}") from exc
            try:
                choice = result["choices"][0]
                action = decode_reply(choice["message"]["content"],
                                      choice.get("finish_reason"))
            except (KeyError, IndexError, TypeError) as exc:
                raise InvalidBotShot("invalid chat response") from exc
            return {key: value for key, value in action.__dict__.items() if value is not None}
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
                    messages=messages,
                    x_trajectory_id=tid, disable_thinking=True,
                    temperature=0.0 if self.shot_spec == "v3" else 1.0,
                    top_p=1.0,
                    max_tokens=4096 if self.shot_spec == "v3" else 320,
                )
                try:
                    choice = completion.choices[0]
                    action = decode_reply(choice.message.content or "",
                                          choice.finish_reason)
                except (AttributeError, IndexError, KeyError, TypeError) as exc:
                    raise InvalidBotShot("invalid chat response") from exc
                client.trajectories.complete(tid, termination_reason="ENV_DONE")
                return {key: value for key, value in action.__dict__.items() if value is not None}
            except InvalidBotShot:
                client.trajectories.complete(tid, termination_reason="ENV_DONE")
                raise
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
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            with self.game.lock:
                self.send_json(200, self.game.state())
        elif path in {"/", "/index.html", "/game.js"}:
            asset = "game.js" if path == "/game.js" else "index.html"
            body = (Path(__file__).with_name(asset)).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8" if asset == "game.js"
                             else "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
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
            if self.path == "/api/reset":
                payload = json.loads(raw) if raw.strip() else {}
                if not isinstance(payload, dict) or payload.keys() - {"rack_seed"}:
                    raise ValueError("Reset accepts only an optional rack_seed")
                if "rack_seed" in payload and payload["rack_seed"] is None:
                    raise ValueError("rack_seed must be a nonnegative safe integer")
                with self.game.lock:
                    self.game.reset(rack_seed=payload.get("rack_seed"))
                    state = self.game.state()
            elif self.path == "/api/shot":
                with self.game.lock:
                    if self.game.turn != 0:
                        raise ValueError("It is the bot's turn")
                    state = self.game.play(raw)
            elif self.path == "/api/bot":
                with self.game.lock:
                    if self.game.turn != 1:
                        raise ValueError("It is your turn")
                    revision = self.game.revision
                    task = self.game.task()
                    probe_state = (self.game.probe_snapshot()
                                   if self.game.bot_protocol == "two-probe" else None)
                    user_prompt = (self.game.bot_user_prompt(task)
                                   if self.game.bot_prompt in {"league-v4", "prompt-v13", "prompt-v14"} and
                                   probe_state is None else None)
                # Inference can take much longer than a shot. Let New Game run
                # while the model is thinking, then discard its stale answer.
                try:
                    if probe_state is not None:
                        action = self.game.bot_action(task, probe_state=probe_state)
                    elif user_prompt is not None:
                        action = self.game.bot_action(task, user_prompt=user_prompt)
                    else:
                        action = self.game.bot_action(task)
                    invalid_shot = None
                except InvalidBotShot as exc:
                    action = None
                    invalid_shot = str(exc)
                with self.game.lock:
                    if self.game.revision != revision:
                        self.send_json(409, {"error": "Game changed while the bot was thinking"})
                        return
                    state = (self.game.forfeit_bot(invalid_shot) if invalid_shot is not None
                             else self.game.play(json.dumps(action)))
            else:
                self.send_error(404)
                return
            self.send_json(200, state)
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.send_json(400, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--deployment-id", default=None)
    model.add_argument("--local-model-url", default=None,
                       help="Local OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    parser.add_argument("--local-model-name", default=None,
                       help="Model name or path advertised by the local server")
    parser.add_argument("--shot-spec", choices=("v2", "v3"), default="v2",
                        help="Use the matching training shot interface for the bot")
    parser.add_argument("--bot-prompt", choices=("shot", "league-v4", "prompt-v13", "prompt-v14"),
                        default="shot",
                        help="Select the observation used by the bot's training run")
    parser.add_argument("--bot-protocol", choices=("one-shot", "two-probe"),
                        default="one-shot",
                        help="Use two guarded previews before each bot shot when the model was trained that way")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    Handler.game = Game(args.deployment_id, args.local_model_url,
                        args.local_model_name, shot_spec=args.shot_spec,
                        bot_prompt=args.bot_prompt, bot_protocol=args.bot_protocol)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
