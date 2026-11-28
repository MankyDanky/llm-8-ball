"""Final-only full-game evaluation with the existing v4 game and prompt.

The packaged v4 opening loader points to the new frozen final openings. Its
full-control parser, observation, reward explanation, and Game.play transition
are unchanged. The packaged v8 engine shim selects guarded Pooltool physics.
"""

from __future__ import annotations

import argparse

from league_v4.harness import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--deployment-id", required=True)
    args = parser.parse_args()
    if not 0 <= args.episode_id < 200:
        parser.error("Final episode ID must be in 0..199")
    run(args.episode_id, "test", "frozen", deployment_id=args.deployment_id)


if __name__ == "__main__":
    main()
