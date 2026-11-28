"""Pinned parent profiles: exact intended browser prompts and 4,096-token cap."""

from __future__ import annotations

from decision_v10.harness import game_from_state
from physics_v3.prompt import SYSTEM_PROMPT


PROFILES = {
    "pilot-v14-4096": {
        "checkpoint_id": "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684",
        "bot_prompt": "prompt-v14",
    },
    "step49-league-v4-4096": {
        "checkpoint_id": "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0",
        "bot_prompt": "league-v4",
    },
}
MAX_OUTPUT_TOKENS = 4096


def shot_messages(state: dict, profile: str) -> list[dict[str, str]]:
    if profile not in PROFILES:
        raise ValueError("Unknown exact-live v18 parent profile")
    game = game_from_state(state)
    game.bot_prompt = PROFILES[profile]["bot_prompt"]
    # Game.bot_user_prompt uses len(history) for the match-shot label. The
    # state stores that public shot number but not the earlier events.
    game.history = [{} for _ in range(state["shot_index"])]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": game.bot_user_prompt()}]
