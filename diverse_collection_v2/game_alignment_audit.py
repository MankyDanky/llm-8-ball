"""Check tactical reward ordering against completed guarded 8-ball games.

The 32 pairs are the frozen safety and position witnesses and their simple
counterfactuals. A deterministic, non-trainable search policy plays both seats
after the candidate shot. Equal winners cannot establish an ordering and are
reported separately. This is a local diagnostic, not a model evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from decision_v10.harness import _play_v3, continue_game, game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from diverse_collection_v1.dataset import HERE as V1_DIR, count, load_state
from diverse_collection_v2.offline_audit import _candidate
from diverse_collection_v2.reward import grade_response


REPORT = Path(__file__).with_name("game_alignment_report.json")
SEARCH_SIMULATIONS = 8
FOLLOWUP_CAP = 40


def _continuation(state: dict, shot: dict, policy: GuardedSearchOpponent) -> dict:
    game = game_from_state(state)
    first = _play_v3(game, json.dumps(shot, separators=(",", ":")))
    winner, followup = continue_game(
        game, policy=policy, max_followup_shots=FOLLOWUP_CAP)
    return {
        "actor_win": None if winner is None else winner == state["turn"],
        "winner": winner,
        "followup_shots": followup,
        "first_called_pot": bool(first["called_pot"]),
        "first_foul": bool(first["foul"]),
    }


def audit(*, search_simulations: int = SEARCH_SIMULATIONS) -> dict:
    witnesses = json.loads((V1_DIR / "selection_witnesses.json").read_text())
    lookup = {(w["split"], w["state_sha256"]): w for w in witnesses}
    policy = GuardedSearchOpponent(search_simulations)
    rows: list[dict] = []
    for split in ("train", "test"):
        for task_id in range(count(split)):
            state = load_state(task_id, split)
            if state["scenario"] == "break":
                continue
            witness = lookup[(split, state["state_sha256"])]
            shots = {
                "witness": witness["shot"],
                "counterfactual": _candidate(witness["shot"], state["scenario"]),
            }
            pair = {"split": split, "task_id": task_id,
                    "scenario": state["scenario"],
                    "state_sha256": state["state_sha256"], "arms": {}}
            for name, shot in shots.items():
                grade = grade_response(json.dumps(shot), state)
                result = _continuation(state, shot, policy)
                pair["arms"][name] = {"reward": grade.reward,
                                      "reward_kind": grade.kind, **result}
            a, b = pair["arms"]["witness"], pair["arms"]["counterfactual"]
            if a["actor_win"] is None or b["actor_win"] is None:
                pair["comparison"] = "unfinished"
            elif a["actor_win"] == b["actor_win"]:
                pair["comparison"] = "same_winner"
            elif a["reward"] == b["reward"]:
                pair["comparison"] = "reward_tied_winner_differs"
            elif (a["reward"] > b["reward"]) == a["actor_win"]:
                pair["comparison"] = "reward_agrees_with_winner"
            else:
                pair["comparison"] = "reward_disagrees_with_winner"
            rows.append(pair)
            print(f"{split}:{task_id} {state['scenario']} {pair['comparison']}", flush=True)
    summary = {}
    for scenario in ("safety", "position", "all"):
        selected = [r for r in rows if scenario == "all" or r["scenario"] == scenario]
        summary[scenario] = {
            "pairs": len(selected),
            "comparisons": dict(Counter(r["comparison"] for r in selected)),
            "witness_wins": sum(r["arms"]["witness"]["actor_win"] is True for r in selected),
            "counterfactual_wins": sum(r["arms"]["counterfactual"]["actor_win"] is True for r in selected),
        }
    return {
        "protocol": "frozen-rare-shot-pair-full-game-alignment-v1",
        "search_simulations_per_followup": search_simulations,
        "followup_shot_cap": FOLLOWUP_CAP,
        "summary": summary,
        "rows": rows,
        "limitations": [
            "The 32 witness-selected states are not representative of all 8-ball games.",
            "The counterfactuals are hand perturbations, not model samples.",
            "Terminal outcomes depend on the fixed search continuation policy.",
            "A small number of differing-winner pairs has high statistical uncertainty.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-simulations", type=int, default=SEARCH_SIMULATIONS)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = audit(search_simulations=args.search_simulations)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
