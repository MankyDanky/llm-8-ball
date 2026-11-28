"""Independent full-game gate with the existing v4 game and prompt.

The packaged v4 opening loader points to the new frozen gate openings. Its
full-control parser, observation, reward explanation, and Game.play transition
are unchanged. The packaged v8 engine shim selects guarded Pooltool physics.
"""

from __future__ import annotations

import argparse

from league_v4.harness import run
from league_v4.openings import TEST_OPENINGS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    test_games = TEST_OPENINGS * 2
    if not 0 <= args.episode_id < test_games:
        parser.error(f"Gate episode ID must be in 0..{test_games - 1}")
    run(args.episode_id, "test", "frozen", deployment_id=args.deployment_id)


if __name__ == "__main__":
    main()
