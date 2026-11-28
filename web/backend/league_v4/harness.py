"""The v4 public game observation used by the v14 advisory."""

from __future__ import annotations

from physics_v2.engine import legal_targets
from physics_v3.prompt import render_prompt
from play.server import Game


def observation(game: Game, shot_number: int) -> str:
    """Current Markov state plus both players' target groups and remaining balls."""
    task = game.task()
    header = (f"Match shot {shot_number + 1}; you are player {game.turn + 1}. "
              f"Your group: {game.groups[game.turn]}; opponent group: "
              f"{game.groups[1 - game.turn]}. ")
    if game.groups[game.turn] == "open":
        present = {ball["id"] for ball in game.balls}
        solids = len(present & {str(i) for i in range(1, 8)})
        stripes = len(present & {str(i) for i in range(9, 16)})
        header += ("The table is open; a legal called pot assigns groups. "
                   f"Solids remaining: {solids}; stripes remaining: {stripes}.")
    else:
        group_counts = [len(legal_targets(game.task(seat)) - {"8"})
                        for seat in (0, 1)]
        header += (f"Your remaining group balls: {group_counts[game.turn]}; "
                   f"opponent remaining group balls: {group_counts[1 - game.turn]}.")
    return header + "\n" + render_prompt(task)
