"""Physical replay of the game-dominant reward on frozen rare-shot pairs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from decision_v10.harness import _play_v3, continue_game, game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from diverse_collection_v1.dataset import HERE as V1_DIR, load_state
from diverse_collection_v2.offline_audit import _candidate
from diverse_collection_v3.reward import grade_response


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "diverse_collection_v2" / "game_alignment_search24_report.json"
REPORT = HERE / "offline_report.json"


def audit() -> dict:
    baseline = json.loads(BASELINE.read_text())
    if baseline["search_simulations_per_followup"] != 24:
        raise ValueError("Expected frozen search24 game report")
    witnesses = json.loads((V1_DIR / "selection_witnesses.json").read_text())
    lookup = {(w["split"], w["state_sha256"]): w for w in witnesses}
    rows = []
    for pair in baseline["rows"]:
        state = load_state(pair["task_id"], pair["split"])
        witness = lookup[(pair["split"], pair["state_sha256"])]
        actions = {"witness": witness["shot"],
                   "counterfactual": _candidate(witness["shot"], pair["scenario"])}
        arms = {}
        for name, shot in actions.items():
            grade = grade_response(json.dumps(shot), state,
                                   search_simulations=24)
            old = pair["arms"][name]
            if old["first_foul"]:
                # Training stops after the physical foul. Reproduce the old
                # terminal continuation here only to document why it would
                # have supplied a misleading win reward.
                if (grade.reward != 0 or grade.kind != "first_shot_foul" or
                        grade.continuation_outcome is not None or
                        grade.winner is not None or grade.followup_shots != 0):
                    raise AssertionError("First-shot foul escaped the zero-reward guard")
                game = game_from_state(state)
                if _play_v3(game, json.dumps(shot)) != grade.first_event:
                    raise AssertionError("Offline foul replay changed its first event")
                winner, followup = continue_game(
                    game, policy=GuardedSearchOpponent(24))
            else:
                winner, followup = grade.winner, grade.followup_shots
            if (winner != old["winner"] or followup != old["followup_shots"] or
                    grade.tactical_reward != old["reward"] or
                    bool(grade.first_event and grade.first_event["foul"]) !=
                    old["first_foul"]):
                raise AssertionError(f"Physical replay changed: {pair['split']}:{pair['task_id']}:{name}")
            arms[name] = {"hybrid_reward": grade.reward,
                          "tactical_reward": grade.tactical_reward,
                          "actor_win": winner == state["turn"],
                          "frozen_continuation_winner": winner,
                          "frozen_continuation_followup_shots": followup,
                          "graded_continuation_outcome": grade.continuation_outcome,
                          "first_foul": old["first_foul"],
                          "grade_kind": grade.kind}
        a, b = arms["witness"], arms["counterfactual"]
        if a["actor_win"] != b["actor_win"]:
            ordering = ("agrees" if
                        (a["hybrid_reward"] > b["hybrid_reward"]) == a["actor_win"]
                        else "disagrees")
        else:
            ordering = "same_winner"
        rows.append({"split": pair["split"], "task_id": pair["task_id"],
                     "scenario": pair["scenario"], "ordering": ordering,
                     "arms": arms})
        print(f"{pair['split']}:{pair['task_id']} {ordering}", flush=True)
    summary = {}
    for scenario in ("safety", "position", "all"):
        selected = [row for row in rows if scenario == "all" or row["scenario"] == scenario]
        tied = [row for row in selected if row["ordering"] == "same_winner"]
        clean_splits = [row for row in selected if
                        row["ordering"] != "same_winner" and
                        not any(arm["first_foul"] for arm in row["arms"].values())]
        deltas = [abs(row["arms"]["witness"]["hybrid_reward"] -
                      row["arms"]["counterfactual"]["hybrid_reward"])
                  for row in tied]
        summary[scenario] = {
            "pairs": len(selected),
            "ordering": dict(Counter(row["ordering"] for row in selected)),
            "first_shot_foul_arms": sum(arm["first_foul"]
                                        for row in selected
                                        for arm in row["arms"].values()),
            "first_shot_foul_actor_win_arms": sum(
                arm["first_foul"] and arm["actor_win"]
                for row in selected for arm in row["arms"].values()),
            "clean_different_winner_pairs": len(clean_splits),
            "clean_different_winner_ordered": sum(
                row["ordering"] == "agrees" for row in clean_splits),
            "same_winner_mean_reward_gap": round(mean(deltas), 6) if deltas else None,
            "same_winner_material_gap_ge_002": sum(delta >= .02 for delta in deltas),
        }
    return {"protocol": "offline-game-dominant-foul-guard-reward-v2",
            "source_full_game_report": str(BASELINE.relative_to(HERE.parent)),
            "summary": summary, "rows": rows,
            "limitations": [
                "Clean-shot winner dominance does not prove model skill gain; first-shot fouls are zero and their frozen continuations are replayed only offline.",
                "Only witness-selected actions were replayed; native model-sample yield is unknown.",
                "A fixed search24 continuation is not a calibrated human-opponent win probability.",
            ]}


if __name__ == "__main__":
    result = audit()
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
