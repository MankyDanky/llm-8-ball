"""Playable 8-ball rules and guarded Pooltool shot simulation."""

from __future__ import annotations

import json
import logging
import secrets

import pooltool as pt
from pooltool.constants import pocketed

from physics_v2.engine import Action, RADIUS, TABLE, legal_targets, valid_cue_position
from physics_v8.guard import score, simulate

POCKET_NAMES = {
    "lb": "bottom-left pocket", "lc": "middle-left pocket", "lt": "top-left pocket",
    "rb": "bottom-right pocket", "rc": "middle-right pocket", "rt": "top-right pocket",
}
logger = logging.getLogger(__name__)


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
    def __init__(self, deployment_id: str, *, rack_seed: int | None = None):
        self.deployment_id = deployment_id
        self.revision = 0
        self.reset(rack_seed=rack_seed)

    @classmethod
    def from_snapshot(cls, snapshot: dict, deployment_id: str) -> "Game":
        """Rebuild a request-local game from a verified session snapshot."""
        game = cls.__new__(cls)
        game.deployment_id = deployment_id
        for name in ("revision", "rack_seed", "balls", "phase", "placement",
                     "groups", "turn", "winner", "message", "last", "history"):
            setattr(game, name, snapshot[name])
        return game

    def snapshot(self) -> dict:
        return {name: getattr(self, name) for name in (
            "revision", "rack_seed", "balls", "phase", "placement", "groups",
            "turn", "winner", "message", "last", "history")}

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
        self.balls = [{"id": ball["id"], "x": float(ball["x"]), "y": float(ball["y"])}
                      for ball in rack["balls"]]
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
                "bot_model": True,
                "bot_source": "trajectory"}

    def play(self, raw: str, *, include_animation: bool = True) -> dict:
        if self.winner is not None:
            raise ValueError("Game is over")
        task = self.task()
        action = Action.parse(raw, task)
        system = simulate(task, action)
        _, details = score(task, action, system)
        potted = set(details["pocketed"])
        final_balls = [{"id": name, "x": round(float(ball.state.rvw[0][0]), 5),
                        "y": round(float(ball.state.rvw[0][1]), 5)}
                       for name, ball in system.balls.items() if name not in potted]
        animation = None
        if include_animation:
            try:
                animation = shot_animation(system, self.turn, action)
            except Exception:
                # The physics result is already complete. Playback sampling is
                # optional and must not discard a legal turn.
                logger.exception("Shot playback sampling failed")
        old_turn = self.turn
        was_break = self.phase == "break"
        if self.phase == "break":
            self.phase = "regular"
        if "8" in potted:
            self.winner = old_turn if not details["foul"] else 1 - old_turn
        self.balls = final_balls
        if "cue" in potted:
            x, y = free_cue_position(self.balls)
            self.balls.append({"id": "cue", "x": round(float(x), 5),
                               "y": round(float(y), 5)})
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
        """Build the v14 public-state observation for this request-local game."""
        task = self.task() if task is None else task
        if task != self.task():
            raise ValueError("Bot prompt task differs from the current game state")
        try:
            from prompt_v14 import observation
            return observation(self, len(self.history))
        except Exception:
            # The searched examples are optional. Keep the bot playable when
            # a candidate physics probe fails on an unusual table layout.
            logger.exception("Bot advice failed; using base observation")
            from league_v4.harness import observation as base_observation
            return base_observation(self, len(self.history))

    def bot_action(self, task: dict | None = None, *, user_prompt: str | None = None) -> dict:
        """Use the exact v19 one-shot v3 deployment request."""
        from physics_v3.prompt import SYSTEM_PROMPT as v3_system
        from physics_v3.schema import parse_shot
        from trajectory import Client

        task = self.task() if task is None else task
        messages = [{"role": "system", "content": v3_system},
                    {"role": "user", "content": user_prompt if user_prompt is not None
                     else self.bot_user_prompt(task)}]
        client = Client(max_retries=1)
        tid = None
        stage = "deployment lookup"

        def finish_trace(reason: str) -> None:
            if tid is None:
                return
            try:
                client.trajectories.complete(tid, termination_reason=reason,
                                             timeout=5)
            except Exception:
                # A telemetry failure after a valid reply must not discard the
                # shot and cause another paid inference on browser retry.
                logger.exception("Bot trajectory completion failed")

        try:
            deployment = client.deployments.retrieve(self.deployment_id,
                                                     timeout=15)
            if deployment.status != "DEPLOYED":
                raise RuntimeError("Bot deployment is not ready")
            stage = "trajectory creation"
            tid = client.trajectories.create(timeout=15).tid
            stage = "model completion"
            completion = client.deployments.create_chat_completion(
                self.deployment_id, model=deployment.test_model_slug,
                messages=messages,
                x_trajectory_id=tid, disable_thinking=True,
                temperature=0.0, top_p=1.0, max_tokens=4096,
                timeout=45,
            )
            stage = "reply parsing"
            try:
                choice = completion.choices[0]
                if choice.finish_reason in {"length", "max_tokens"}:
                    raise InvalidBotShot("model response was truncated")
                if choice.finish_reason not in (None, "stop"):
                    raise InvalidBotShot("model response did not finish normally")
                if not isinstance(choice.message.content, str):
                    raise InvalidBotShot("invalid chat response")
                action = parse_shot(choice.message.content, task).action
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, InvalidBotShot):
                    raise
                raise InvalidBotShot(f"invalid shot ({exc})") from exc
            finish_trace("ENV_DONE")
            return {key: value for key, value in action.__dict__.items() if value is not None}
        except InvalidBotShot:
            finish_trace("ENV_DONE")
            raise
        except Exception:
            logger.exception("Bot action failed during %s", stage)
            finish_trace("ERROR")
            raise
