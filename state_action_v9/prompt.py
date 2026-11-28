"""Minimal action-format ablation of the validated v3 observation.

The physical shot, state serialization, rules, and advisory hints stay exactly
v3. Only the optional equivalent pot-angle form is described to the actor.
"""

from __future__ import annotations

from league_v4.harness import observation as v4_observation
from physics_v3.prompt import SYSTEM_PROMPT, render_prompt as render_v3_prompt


def render_prompt(task: dict, *, hint_limit: int = 12) -> str:
    base = render_v3_prompt(task, hint_limit=hint_limit)
    if task["phase"] != "regular":
        return base
    addition = (
        "For intent=pot, you may replace angle_deg with aim_offset_deg. Offset 0 "
        "aims from the cue center (or cue_x/y) to the ghost center two ball radii "
        "behind call_ball on its line to call_pocket; positive rotates "
        "counterclockwise. Any finite offset works. Use exactly one angle field; "
        "all other fields stay required. Absolute angle_deg also remains available."
    )
    # Keep every v3 state and hint line intact, so this is an action-only ablation.
    lines = base.splitlines()
    lines[0] = lines[0].replace("Required JSON shape:", "Default JSON shape:")
    return "\n".join(lines + [addition])


def observation(game, shot_number: int) -> str:
    """Keep the exact league context header; change only the shot action text."""
    baseline = v4_observation(game, shot_number)
    original_shot_text = render_v3_prompt(game.task())
    if not baseline.endswith(original_shot_text):
        raise RuntimeError("The league observation no longer ends with the v3 shot view")
    return baseline[:-len(original_shot_text)] + render_prompt(game.task())
