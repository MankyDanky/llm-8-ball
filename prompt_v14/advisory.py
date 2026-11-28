"""Compact, physically checked shot examples from the public table only.

This is a local prompt candidate. It reuses v13's bounded guarded search,
including its strict v3 shot parser and playable-game physics. No dataset
metadata, reward witness, private grader value, or future table is consulted.
"""

from __future__ import annotations

import json

from prompt_v13.advisory import (DEFAULT_SIMULATIONS, Candidate, SearchReport,
                                 search)


def _action(item: Candidate) -> str:
    return json.dumps(item.shot, separators=(",", ":"))


def _event(item: Candidate) -> str:
    return (f"first hit={item.first_hit}; pocketed={','.join(item.pocketed) or 'none'}; "
            f"cue end=({item.cue_final[0]:.4f},{item.cue_final[1]:.4f})")


def _paired_spins(report: SearchReport) -> list[Candidate]:
    """Retain only helpful side-spin shots with a checked zero-spin twin."""
    zero_spin_pots = {json.dumps(pot.shot, sort_keys=True): pot
                      for pot in report.pot if not pot.foul and pot.called_pot and
                      pot.next_access is not None and pot.shot["side_spin"] == 0}
    ranked = []
    for spin in report.spin:
        if (spin.foul or not spin.called_pot or spin.next_access is None or
                spin.spin_gain is None or spin.spin_gain <= 0.01 or
                spin.shot["side_spin"] == 0):
            continue
        baseline_shot = {**spin.shot, "side_spin": 0.0}
        baseline = zero_spin_pots.get(json.dumps(baseline_shot, sort_keys=True))
        if baseline is None or abs(spin.next_access - baseline.next_access -
                                   spin.spin_gain) > 0.000002:
            continue
        ranked.append(spin)
    return sorted(ranked, key=lambda item: (-item.spin_gain,
                                           json.dumps(item.shot, sort_keys=True)))


def _good_safeties(report: SearchReport) -> list[Candidate]:
    return sorted((item for item in report.safety
                   if not item.foul and not item.called_pot and
                   item.next_access is not None and
                   item.safety_gain is not None and item.safety_gain > 0.05),
                  key=lambda item: (-item.safety_gain,
                                    json.dumps(item.shot, sort_keys=True)))


def _distinct_pots(report: SearchReport) -> list[Candidate]:
    ranked = sorted((item for item in report.pot
                     if item.win or (not item.foul and item.called_pot)),
                    key=lambda item: (-int(item.win), -(item.next_access or 0),
                                      json.dumps(item.shot, sort_keys=True)))
    seen_balls = set()
    distinct = []
    for item in ranked:
        ball = item.shot["call_ball"]
        if ball not in seen_balls:
            distinct.append(item)
            seen_balls.add(ball)
        if len(distinct) == 2:
            break
    return distinct


def format_report(report: SearchReport) -> str:
    """Show useful positional and defensive examples before basic pots."""
    lines = [f"Guarded Pooltool public-table advice: {report.simulations} shots "
             f"simulated ({report.physics_failures} failed probes omitted). "
             "These checked examples are optional."]
    for item in _paired_spins(report)[:1]:
        zero_access = item.next_access - item.spin_gain
        lines.append(f"SIDE-SPIN POSITION {_action(item)} -> called pot; actor next "
                     f"direct-pot access {zero_access:.3f} (identical zero-spin shot) "
                     f"to {item.next_access:.3f}; delta {item.spin_gain:+.3f}; "
                     f"{_event(item)}.")
    for item in _good_safeties(report)[:1]:
        unchanged_access = item.next_access + item.safety_gain
        lines.append(f"SAFETY {_action(item)} -> clean turnover; opponent next "
                     f"direct-pot access {unchanged_access:.3f} (unchanged table, "
                     f"immediate pass/no defense) to {item.next_access:.3f}; "
                     f"delta {-item.safety_gain:+.3f}; {_event(item)}.")
    for item in _distinct_pots(report):
        outcome = ("legal 8-ball win" if item.win else
                   f"called pot; actor next direct-pot access≈{item.next_access:.3f}"
                   if item.next_access is not None else "called pot")
        lines.append(f"POT {_action(item)} -> {outcome}; {_event(item)}.")
    lines.append("Access is a geometric proxy, not a win probability. You may choose "
                 "any legal angle, power, side/top spin, elevation, cue placement, "
                 "ball/pocket call, or safety; unlisted shots remain available.")
    return "\n".join(lines)


def render_advice(task: dict, *, max_simulations: int = DEFAULT_SIMULATIONS) -> str:
    """Render advice using the same bounded search as v13."""
    report = search(task, max_simulations=max_simulations)
    return ("" if task["phase"] == "break" or max_simulations == 0
            else format_report(report))


def observation(game: object, shot_number: int,
                *, max_simulations: int = DEFAULT_SIMULATIONS) -> str:
    """Append optional advice to the established full-control v4 observation."""
    from league_v4.harness import observation as v4_observation

    base = v4_observation(game, shot_number)
    if game.phase == "break" or max_simulations == 0:
        return base
    return base + "\n" + render_advice(game.task(), max_simulations=max_simulations)
