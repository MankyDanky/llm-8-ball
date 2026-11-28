"""Give every legal open-table ball one advisory pot geometry row.

This is a separate, opt-in observation. The playable bot and uploaded specs
continue to import ``league_v4.harness.observation`` unchanged.
"""

from __future__ import annotations

from physics_v2.engine import TABLE, legal_targets
from physics_v3.planner import build_hints
from physics_v3.prompt import render_prompt as current_shot_prompt
from league_v4.harness import observation as current_observation


DEFAULT_HINT_LIMIT = 12


def select_hints(task: dict, *, hint_limit: int = DEFAULT_HINT_LIMIT) -> list[dict]:
    """Select one best-ranked pair per legal ball, then fill by current rank.

    ``hint_limit`` remains the normal budget, except that an open table gets
    enough rows to represent all legal balls. Every selected pair comes from
    the existing planner, so the geometry calculations and ranks are shared.
    """
    if hint_limit < 0:
        raise ValueError("hint_limit must be nonnegative")
    if task["phase"] == "break" or hint_limit == 0:
        return []
    if task["group"] != "open":
        return build_hints(task, limit=hint_limit)

    targets = legal_targets(task)
    # The planner sorts every legal ball/pocket pair before slicing its hints.
    ranked = build_hints(task, limit=len(TABLE.pockets) * len(targets))
    budget = max(hint_limit, len(targets))
    seen_balls: set[str] = set()
    selected: list[dict] = []
    selected_pairs: set[tuple[str, str]] = set()
    for hint in ranked:
        if hint["ball"] not in seen_balls:
            selected.append(hint)
            seen_balls.add(hint["ball"])
            selected_pairs.add((hint["ball"], hint["pocket"]))
    if seen_balls != targets:
        raise ValueError("Planner failed to describe every legal ball")
    for hint in ranked:
        pair = (hint["ball"], hint["pocket"])
        if len(selected) >= budget:
            break
        if pair not in selected_pairs:
            selected.append(hint)
            selected_pairs.add(pair)
    return selected


def render_prompt(task: dict, *, hint_limit: int = DEFAULT_HINT_LIMIT) -> str:
    """Use the current v3 controls and rules with open-table hint coverage."""
    if task["phase"] == "break" or task["group"] != "open" or hint_limit == 0:
        return current_shot_prompt(task, hint_limit=hint_limit)

    # Current rendering puts advisory hints at the end. Rendering with zero
    # hints gives the exact current action schema, rules and complete ball list.
    lines = [current_shot_prompt(task, hint_limit=0)]
    hints = select_hints(task, hint_limit=hint_limit)
    if hints:
        lines.append("Direct-pot starting geometry (ball/pocket: ghost aim°, cut°, "
                     "cue distance, object distance, cue lane, object lane; "
                     "clear means no stationary-ball blocker):")
        for hint in hints:
            cue_lane = "clear" if hint["cue_lane_clear"] else "/".join(hint["cue_blockers"])
            object_lane = "clear" if hint["object_lane_clear"] else "/".join(hint["object_blockers"])
            placement = (f"; cue=({hint['cue_x']:.4f},{hint['cue_y']:.4f})"
                         if "cue_x" in hint else "")
            lines.append(
                f"{hint['ball']}/{hint['pocket']}: {hint['ghost_angle_deg']:.2f}°, "
                f"{hint['cut_deg']:.1f}°, {hint['cue_distance']:.3f}, "
                f"{hint['object_distance']:.3f}, {cue_lane}, {object_lane}{placement}"
            )
        lines.append("Ghost aims are approximate; adjust angle, power, spin, elevation, "
                     "and cue placement as needed. Other balls/pockets and all real-valued "
                     "controls remain available.")
    return "\n".join(lines)


def observation(game: object, shot_number: int, *, hint_limit: int = DEFAULT_HINT_LIMIT) -> str:
    """Keep the league-v4 match header and replace only its shot-hint tail."""
    text = current_observation(game, shot_number)
    if hint_limit == DEFAULT_HINT_LIMIT and (
            game.phase == "break" or game.groups[game.turn] != "open"):
        return text
    original_tail = current_shot_prompt(game.task())
    if not text.endswith(original_tail):
        raise ValueError("Current league observation no longer ends with v3 shot prompt")
    return text[:-len(original_tail)] + render_prompt(game.task(), hint_limit=hint_limit)
