"""Start the unchanged v4 full-game loop at a frozen, physically varied break.

Only episode identity and initial Game state differ from league-v4. The same
v3 full-control parser, observation, guarded Pooltool transition, opponent,
80-shot bound, and 92/8 native reward run to the actual game ending.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from league_v4 import harness as base
from play.server import Game

from decision_game_break_gate_v13.openings import TEST_OPENINGS, TEST_SEED_BASE, load_opening


TEST_GAMES = TEST_OPENINGS * 2
_BASE_RESULT = base._result


def episode_identity(episode_id: int, split: str) -> tuple[int, int]:
    if split != "test" or type(episode_id) is not int or not 0 <= episode_id < TEST_GAMES:
        raise ValueError("Varied-break gate is test-only and needs episode 0..199")
    return TEST_SEED_BASE + episode_id // 2, episode_id % 2


def new_game(episode_id: int, split: str) -> Game:
    seed, _ = episode_identity(episode_id, split)
    opening = load_opening(seed)
    game = Game()
    game.balls = [ball.copy() for ball in opening["balls"]]
    game.phase = "break"
    game.placement = "behind_line"
    game.groups = ["open", "open"]
    game.turn = 0
    game.winner = None
    game.history = []
    game.last = None
    game.opening_sha256 = opening["state_sha256"]
    game.rack_geometry_sha256 = opening["geometry_sha256"]
    game.rack_seed = seed
    return game


@dataclass(frozen=True)
class BreakResult:
    original: Any
    rack_geometry_sha256: str
    first_shot_phase: str | None
    break_shooter: int | None
    break_pocketed: list[str]
    break_foul: bool | None
    break_first_hit: str | None
    break_winner_after: int | None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def summary(self) -> dict:
        return self.original.summary() | {
            "opening_phase": "break",
            "rack_geometry_sha256": self.rack_geometry_sha256,
            "first_shot_phase": self.first_shot_phase,
            "break_shooter": self.break_shooter,
            "break_pocketed": self.break_pocketed,
            "break_foul": self.break_foul,
            "break_first_hit": self.break_first_hit,
            "break_winner_after": self.break_winner_after,
        }


def _result(game: Game, *args: Any, **kwargs: Any) -> BreakResult:
    result = _BASE_RESULT(game, *args, **kwargs)
    first = game.history[0] if game.history else None
    if first is not None and first.get("phase_before") != "break":
        raise RuntimeError("Varied-break episode bypassed its opening break")
    return BreakResult(
        original=result,
        rack_geometry_sha256=game.rack_geometry_sha256,
        first_shot_phase=first["phase_before"] if first else None,
        break_shooter=first["player"] if first else None,
        break_pocketed=list(first["pocketed"]) if first else [],
        break_foul=bool(first["foul"]) if first else None,
        break_first_hit=first["first_hit"] if first else None,
        break_winner_after=first["winner_after"] if first else None,
    )


def _install() -> None:
    # A managed worker runs one episode. Patching only these module globals
    # preserves the exact source implementation of all v4 gameplay functions.
    base.episode_identity = episode_identity
    base.new_game = new_game
    base._result = _result


def play_episode(*args: Any, **kwargs: Any) -> BreakResult:
    _install()
    return base.play_episode(*args, **kwargs)


def run(episode_id: int, deployment_id: str) -> None:
    episode_identity(episode_id, "test")
    _install()
    base.run(episode_id, "test", "frozen", deployment_id=deployment_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    run(args.episode_id, args.deployment_id)


if __name__ == "__main__":
    main()
