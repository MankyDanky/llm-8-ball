"""Public-state, bounded physics advice that never narrows the shot contract.

The existing fixed search opponent chooses one zero-spin action. This module
uses its direct-pot geometry and guarded Pooltool simulator to report several
checked outcomes, including defensive turnovers and side-spin variants. It
does not use dataset labels, private witnesses, a model, or a future game state.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from physics_v2.engine import TABLE, legal_targets, validate_task
from physics_v3.planner import build_hints
from physics_v3.schema import parse_shot
from physics_v6.reward import next_pot_opportunity, successor_state
from physics_v8.guard import PhysicsStateError
from play.server import score as guarded_score, simulate as guarded_simulate


DEFAULT_SIMULATIONS = 32


@dataclass(frozen=True)
class Candidate:
    kind: str
    shot: dict
    first_hit: str | None
    pocketed: tuple[str, ...]
    called_pot: bool
    foul: bool
    cue_final: tuple[float, float]
    next_access: float | None
    win: bool
    spin_gain: float | None = None
    safety_gain: float | None = None


@dataclass(frozen=True)
class SearchReport:
    simulations: int
    physics_failures: int
    pot: tuple[Candidate, ...]
    safety: tuple[Candidate, ...]
    spin: tuple[Candidate, ...]


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _complement(group: str) -> str:
    return {"solids": "stripes", "stripes": "solids", "open": "open"}[group]


def _priority_hints(task: dict) -> tuple[list[dict], list[dict]]:
    ranked = build_hints(task, limit=len(TABLE.pockets) * len(legal_targets(task)))
    distinct = list(dict.fromkeys(hint["ball"] for hint in ranked))
    coverage = [next(hint for hint in ranked if hint["ball"] == ball)
                for ball in distinct]
    priority = []
    seen = set()
    for hint in ranked[:4] + coverage[:4] + ranked:
        pair = (hint["ball"], hint["pocket"])
        if pair not in seen:
            seen.add(pair)
            priority.append(hint)
    return priority, coverage


def _pot_payload(task: dict, hint: dict, *, offset: float = 0.0,
                 power: float | None = None) -> dict:
    distance = hint["cue_distance"] + hint["object_distance"]
    if power is None:
        power = max(0.28, min(0.78, 0.23 + 0.13 * distance))
    payload = {
        "intent": "pot", "angle_deg": round((hint["ghost_angle_deg"] + offset) % 360, 4),
        "power": round(power, 4), "side_spin": 0.0, "top_spin": 0.0,
        "elevation_deg": 0.0, "call_ball": hint["ball"],
        "call_pocket": hint["pocket"],
    }
    if task["placement"] != "none":
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        payload.update(cue_x=hint.get("cue_x", cue["x"]),
                       cue_y=hint.get("cue_y", cue["y"]))
    return payload


def _safety_payloads(task: dict) -> list[dict]:
    cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
    targets = sorted((ball for ball in task["balls"]
                      if ball["id"] in legal_targets(task)),
                     key=lambda ball: (math.dist((ball["x"], ball["y"]),
                                                 (cue["x"], cue["y"])),
                                       int(ball["id"])))
    payloads = []
    for ball in targets[:3]:
        angle = math.degrees(math.atan2(ball["y"] - cue["y"],
                                        ball["x"] - cue["x"])) % 360
        for power in (0.45, 0.25):
            payload = {"intent": "safety", "angle_deg": round(angle, 4),
                       "power": power, "side_spin": 0.0, "top_spin": 0.0,
                       "elevation_deg": 0.0}
            if task["placement"] != "none":
                payload.update(cue_x=cue["x"], cue_y=cue["y"])
            payloads.append(payload)
    return payloads


def search(task: dict, *, max_simulations: int = DEFAULT_SIMULATIONS) -> SearchReport:
    """Simulate at most ``max_simulations`` public-state candidate shots.

    Successor access is a geometric direct-pot proxy, not a win probability.
    Failed physics candidates are omitted and counted, never scored as fouls.
    Every returned shot is accepted by the same strict v3 parser as the game.
    """
    validate_task(task)
    if (guarded_simulate.__module__ != "physics_v8.guard" or
            guarded_score.__module__ != "physics_v8.guard"):
        raise RuntimeError("Search advisory requires the guarded playable physics")
    if type(max_simulations) is not int or max_simulations < 0:
        raise ValueError("max_simulations must be a nonnegative integer")
    if task["phase"] == "break" or max_simulations == 0:
        return SearchReport(0, 0, (), (), ())

    # The actor's public task is sufficient to reconstruct relative groups.
    # No episode ID, witness, private grader input, or opponent model is read.
    public_task = {"phase": task["phase"], "placement": task["placement"],
                   "group": task["group"],
                   "balls": [ball.copy() for ball in task["balls"]],
                   "turn": 0, "groups": [task["group"], _complement(task["group"])]}
    opponent_access_before = next_pot_opportunity(
        {**public_task, "group": public_task["groups"][1]})
    simulations = 0
    physics_failures = 0
    seen_actions: set[str] = set()
    pots: list[Candidate] = []
    safeties: list[Candidate] = []
    spins: list[Candidate] = []

    def attempt(payload: dict, kind: str,
                baseline_access: float | None = None) -> Candidate | None:
        nonlocal simulations, physics_failures
        if simulations >= max_simulations:
            return None
        try:
            shot = parse_shot(_canonical(payload), public_task)
        except ValueError:
            # Rounded ball-in-hand hints sometimes land on a ball boundary;
            # retry the current valid cue location just like fixed search.
            if public_task["placement"] == "none":
                return None
            cue = next(ball for ball in public_task["balls"] if ball["id"] == "cue")
            payload = {**payload, "cue_x": cue["x"], "cue_y": cue["y"]}
            try:
                shot = parse_shot(_canonical(payload), public_task)
            except ValueError:
                return None
        key = _canonical(shot.payload)
        if key in seen_actions:
            return None
        seen_actions.add(key)
        simulations += 1
        try:
            system = guarded_simulate(public_task, shot.action)
            _, event = guarded_score(public_task, shot.action, system)
        except (PhysicsStateError, AssertionError):
            # Pooltool can occasionally assert at a pocket jaw. A failed
            # advisory probe is not a foul or evidence against the actor.
            physics_failures += 1
            return None
        successor = successor_state(public_task, shot, system, event)
        clean = not event["foul"]
        called = bool(event["called_pot"])
        access = None
        if clean and successor is not None:
            if kind in {"pot", "spin"} and called and successor["retained"]:
                access = next_pot_opportunity(successor)
            elif kind == "safety" and not successor["retained"]:
                access = next_pot_opportunity(successor)
        win = clean and "8" in event["pocketed"]
        return Candidate(
            kind=kind, shot=shot.payload, first_hit=event["first_hit"],
            pocketed=tuple(event["pocketed"]), called_pot=called,
            foul=bool(event["foul"]),
            cue_final=tuple(event["cue_final"]), next_access=access,
            win=win,
            spin_gain=(round(access - baseline_access, 6)
                       if kind == "spin" and access is not None and
                       baseline_access is not None else None),
            safety_gain=(round(opponent_access_before - access, 6)
                         if kind == "safety" and access is not None else None),
        )

    priority, coverage = _priority_hints(public_task)
    # Four top geometry rows and four distinct-target rows give the model
    # checked options without copying the fixed opponent's one-shot answer.
    for hint in priority[:8]:
        candidate = attempt(_pot_payload(public_task, hint), "pot")
        if candidate is not None:
            pots.append(candidate)

    # Try nearby aim changes, then a gentler shot. Both often change jaw and
    # cue-ball outcomes while retaining the exact same called-shot contract.
    for hint in coverage[:3]:
        for offset in (-1.2, 1.2):
            candidate = attempt(_pot_payload(public_task, hint, offset=offset), "pot")
            if candidate is not None:
                pots.append(candidate)
    for hint in coverage[:3]:
        for power in (0.14, 0.22):
            candidate = attempt(_pot_payload(public_task, hint, power=power), "pot")
            if candidate is not None:
                pots.append(candidate)

    for payload in _safety_payloads(public_task)[:4]:
        candidate = attempt(payload, "safety")
        if candidate is not None:
            safeties.append(candidate)

    # Side-spin comparisons use the same angle, power, call and placement as
    # an already simulated successful zero-spin pot. No witness is injected.
    baseline_pots = sorted((item for item in pots if item.win or
                            (not item.foul and item.called_pot and
                             item.next_access is not None)),
                           key=lambda item: (item.win, item.next_access or 0),
                           reverse=True)
    for baseline in baseline_pots[:4]:
        if baseline.win:
            continue
        for side in (-0.55, 0.55):
            candidate = attempt({**baseline.shot, "side_spin": side}, "spin",
                                baseline.next_access)
            if candidate is not None:
                spins.append(candidate)

    return SearchReport(simulations, physics_failures,
                        tuple(pots), tuple(safeties), tuple(spins))


def _action(candidate: Candidate) -> str:
    return json.dumps(candidate.shot, separators=(",", ":"))


def _outcome(candidate: Candidate) -> str:
    if candidate.win:
        return "legal 8-ball win"
    if candidate.kind == "safety":
        return (f"clean turnover; opponent direct-pot access≈{candidate.next_access:.3f}; "
                f"drop from current table={candidate.safety_gain:+.3f}"
                if candidate.next_access is not None and candidate.safety_gain is not None
                else "no clean turnover")
    if candidate.kind == "spin":
        return (f"called pot; next direct-pot access≈{candidate.next_access:.3f}; "
                f"gain vs same zero-spin shot={candidate.spin_gain:+.3f}"
                if candidate.next_access is not None and candidate.spin_gain is not None
                else "no retained called pot")
    return (f"called pot; next direct-pot access≈{candidate.next_access:.3f}"
            if candidate.next_access is not None else "no retained called pot")


def format_report(report: SearchReport) -> str:
    """Format only physically checked examples from one bounded search."""
    good_pots = sorted((item for item in report.pot if item.win or
                        (not item.foul and item.called_pot)),
                       key=lambda item: (item.win, item.next_access or 0),
                       reverse=True)
    distinct_pots = []
    seen_balls = set()
    for item in good_pots:
        ball = item.shot["call_ball"]
        if ball not in seen_balls:
            distinct_pots.append(item)
            seen_balls.add(ball)
        if len(distinct_pots) == 3:
            break
    good_safeties = sorted((item for item in report.safety
                            if not item.foul and item.safety_gain is not None and
                            item.safety_gain > 0.05),
                           key=lambda item: item.safety_gain, reverse=True)
    good_spins = sorted((item for item in report.spin
                         if not item.foul and item.called_pot and
                         item.spin_gain is not None and item.spin_gain > 0.01),
                        key=lambda item: item.spin_gain, reverse=True)

    lines = [f"Guarded Pooltool search advice: {report.simulations} candidate shots "
             f"simulated on this public table ({report.physics_failures} physics failures "
             "omitted). These examples are optional, not an action menu."]
    for label, items in (("POT", distinct_pots[:3]),
                         ("SAFETY", good_safeties[:1]),
                         ("SIDE-SPIN POSITION", good_spins[:1])):
        if not items:
            lines.append(f"{label}: no qualifying example found within this search budget.")
        for item in items:
            lines.append(f"{label} {_action(item)} -> {_outcome(item)}; "
                         f"first hit={item.first_hit}; pocketed={','.join(item.pocketed) or 'none'}; "
                         f"cue end=({item.cue_final[0]:.4f},{item.cue_final[1]:.4f}).")
    lines.append("The access number is a geometric proxy, not a game-win chance. "
                 "You may choose any legal angle, power, spin, elevation, cue placement, "
                 "ball/pocket call, or safety; unlisted shots remain available.")
    return "\n".join(lines)


def render_advice(task: dict, *, max_simulations: int = DEFAULT_SIMULATIONS) -> str:
    """Return compact factual examples; omit failed or unhelpful candidates."""
    report = search(task, max_simulations=max_simulations)
    return ("" if task["phase"] == "break" or max_simulations == 0
            else format_report(report))


def observation(game: object, shot_number: int,
                *, max_simulations: int = DEFAULT_SIMULATIONS) -> str:
    """Keep the league-v4 state/action/rules text and append optional advice."""
    from league_v4.harness import observation as current_observation

    base = current_observation(game, shot_number)
    if game.phase == "break" or max_simulations == 0:
        return base
    return base + "\n" + render_advice(game.task(), max_simulations=max_simulations)
