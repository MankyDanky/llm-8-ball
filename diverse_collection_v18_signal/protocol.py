"""Browser-compatible one-shot observations for playable and training parents."""

from __future__ import annotations

import hashlib
import json

from decision_v10.dataset import state_fingerprint
from decision_v10.harness import game_from_state
from physics_v3.prompt import SYSTEM_PROMPT


PROFILES = {
    "pilot-v14-4096": "prompt-v14",
    "step49-league-v4-4096": "league-v4",
}
PLAYABLE_FIXED_PROFILE = "step49-league-v4-4096"
PILOT_CANDIDATE_PROFILE = "pilot-v14-4096"
POLICY_TURN_TOKEN_CAP = 4096


def public_state_sha256(game: object) -> str:
    return state_fingerprint({"phase": game.phase, "placement": game.placement,
                              "turn": game.turn, "groups": game.groups,
                              "balls": game.balls})


def messages(state: dict, profile: str) -> list[dict[str, str]]:
    """Call the same Game.bot_user_prompt method used by the browser bot."""
    if profile not in PROFILES:
        raise ValueError("Select an exact v17 live protocol first")
    game = game_from_state(state)
    game.bot_prompt = PROFILES[profile]
    # The source's public shot index is the live game's prior-shot count. Only
    # its length affects the text; no past action or outcome is disclosed.
    game.history = [{} for _ in range(state["shot_index"])]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": game.bot_user_prompt()}]


def prompt_sha256(state: dict, profile: str) -> str:
    raw = json.dumps(messages(state, profile), sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()
