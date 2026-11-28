"""Small local paired-rack sanity check of the third holdout policy."""

from __future__ import annotations

import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from diverse_collection_v18_signal.manifest import rows_for as signal_rows_for
from league_v4.opponents import PhysicsSearchOpponent
from play.server import Game
from v19_third_policy_audit import PositionScoreOpponent


RACKS = tuple(75013041 + offset for offset in range(12))
SHOT_CAP = 40
HERE = Path(__file__).resolve().parent
REPORT = HERE / "v19_third_policy_sanity_match_report.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def play_one(item: tuple[int, int]) -> dict:
    seed, position_seat = item
    game = Game(shot_spec="v3")
    game.reset(rack_seed=seed)
    position = PositionScoreOpponent()
    primary = PhysicsSearchOpponent(8)
    counts = {"position": {"shots": 0, "fouls": 0, "called_pots": 0},
              "primary": {"shots": 0, "fouls": 0, "called_pots": 0}}
    for _ in range(SHOT_CAP):
        if game.winner is not None:
            break
        side = "position" if game.turn == position_seat else "primary"
        policy = position if side == "position" else primary
        reply = policy(game.task(), "")
        raw = reply if isinstance(reply, str) else reply.raw
        game.play(raw, include_animation=False)
        stats = counts[side]
        stats["shots"] += 1
        stats["fouls"] += int(game.last["foul"])
        stats["called_pots"] += int(game.last["called_pot"])
    return {"rack_seed": seed, "position_seat": position_seat,
            "winner": game.winner, "position_won":
                None if game.winner is None else game.winner == position_seat,
            "shots": len(game.history), "counts": counts}


def main() -> None:
    source_racks = {r["rack_seed"] for r in signal_rows_for("full1608")}
    if len(RACKS) != len(set(RACKS)) or set(RACKS) & source_racks:
        raise ValueError("Sanity-match racks overlap the v18 native screen")
    tasks = [(rack, seat) for rack in RACKS for seat in (0, 1)]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(play_one, tasks))
    result = {"version": "v19-third-policy-sanity-match-v1",
              "interpretation": "Descriptive local policy-strength check; not a reward gate or model test",
              "pool_game": "play.server.Game(shot_spec='v3')",
              "pool_server_sha256": sha(HERE / "play/server.py"),
              "position_policy": "v19_third_policy_audit.PositionScoreOpponent(candidates=6)",
              "position_policy_sha256": sha(HERE / "v19_third_policy_audit.py"),
              "reference_policy": "league_v4.PhysicsSearchOpponent(max_simulations=8)",
              "reference_policy_sha256": sha(HERE / "league_v4/opponents.py"),
              "replay_script": str(Path(__file__).resolve()),
              "replay_script_sha256": sha(Path(__file__).resolve()),
              "rack_seeds": list(RACKS), "both_seats": True,
              "racks_disjoint_from_v18_screen": True,
              "shot_cap_per_game": SHOT_CAP,
              "games": len(rows),
              "position_wins": sum(r["position_won"] is True for r in rows),
              "reference_wins": sum(r["position_won"] is False for r in rows),
              "unfinished": sum(r["position_won"] is None for r in rows),
              "rows": rows}
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
