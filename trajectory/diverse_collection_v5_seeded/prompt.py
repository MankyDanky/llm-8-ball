"""Deterministic presentation variation without changing playable shot controls.

The seed depends only on the public pre-shot rule state and a caller-supplied
repeat index. The underlying v4 observation and v14 checked examples are
unchanged; only example order and one optional exploration cue rotate.
"""

from __future__ import annotations

import hashlib

from decision_v10.dataset import state_fingerprint
from league_v4.harness import observation as v4_observation
from prompt_v13.advisory import DEFAULT_SIMULATIONS, search
from prompt_v14.advisory import format_report


DOMAIN = "eight-ball-public-presentation-seed-v1"
FULL_CONTROL = ("You may choose any legal angle, power, side/top spin, elevation, "
                "cue-ball placement, ball/pocket call, or safety intent. "
                "Unlisted shots remain available.")
CUES = (
    "Optional exploration: consider another direct-pot line or, on a break, another legal first-contact line.",
    "Optional exploration: compare cue-ball position and next-shot access after the contact.",
    "Optional exploration: consider a clean defensive leave or, on a break, a controlled spread.",
    "Optional exploration: consider another legal bank, rail, or break-contact geometry.",
)


def public_state_sha256(game: object) -> str:
    """Use exactly the rule and physical table facts in the v5 source identity."""
    return state_fingerprint({"phase": game.phase, "placement": game.placement,
                              "turn": game.turn, "groups": game.groups,
                              "balls": game.balls})


def presentation_seed(state_sha256: str, repeat_index: int) -> str:
    if (not isinstance(state_sha256, str) or len(state_sha256) != 64 or
            any(char not in "0123456789abcdef" for char in state_sha256)):
        raise ValueError("Expected a lowercase public state SHA-256")
    if type(repeat_index) is not int or not 0 <= repeat_index < 4:
        raise ValueError("Presentation repeat index must be 0..3")
    digest = hashlib.sha256(
        f"{DOMAIN}:{state_sha256}:{repeat_index}".encode()).hexdigest()
    # The leading nibble encodes the cue rotation so the logged seed alone
    # determines both the cue and checked-example ordering.
    return f"{_cue_index(state_sha256, repeat_index):x}{digest[1:]}"


def _cue_index(state_sha256: str, repeat_index: int) -> int:
    # A public-state offset rotates all four cues exactly once per table.
    offset = int(hashlib.sha256(f"{DOMAIN}:{state_sha256}:cue".encode()).hexdigest()[:8], 16)
    return (offset + repeat_index) % len(CUES)


def _advice_lines(game: object, seed: str, max_simulations: int) -> list[str]:
    if game.phase == "break" or max_simulations == 0:
        return []
    report = search(game.task(), max_simulations=max_simulations)
    original = format_report(report).splitlines()
    header, footer = original[0], original[-1]
    examples = original[1:-1]
    # Stable across Python processes and runtimes. The candidate bytes and
    # checked physical results are not touched.
    ordered = sorted(examples,
                     key=lambda line: hashlib.sha256(f"{seed}:{line}".encode()).hexdigest())
    return [header, *ordered, footer]


def observation(game: object, shot_number: int, repeat_index: int,
                *, max_simulations: int = DEFAULT_SIMULATIONS) -> str:
    """The exact inference/training observation for a selected public seed."""
    state_sha = public_state_sha256(game)
    seed = presentation_seed(state_sha, repeat_index)
    base = v4_observation(game, shot_number)
    advice = _advice_lines(game, seed, max_simulations)
    cue = CUES[int(seed[0], 16)]
    return "\n".join((base,
                      f"Public presentation seed: {seed}. Optional examples and cue only.",
                      *advice, cue, FULL_CONTROL))
