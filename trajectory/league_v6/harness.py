"""Managed entrypoint for the unchanged v4 full-game match implementation.

The v6 manifest assigns a frozen or physics opponent to each training episode.
All game transitions, observations, actions, and rewards stay in the v4 harness.
"""

from __future__ import annotations

import argparse

from league_v4.harness import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--opponent", choices=("physics", "frozen"), required=True)
    parser.add_argument("--deployment-id")
    parser.add_argument("--search-simulations", type=int, default=24)
    args = parser.parse_args()
    run(args.episode_id, args.split, args.opponent,
        deployment_id=args.deployment_id,
        search_simulations=args.search_simulations)


if __name__ == "__main__":
    main()
