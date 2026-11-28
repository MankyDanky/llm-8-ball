"""Reproducible local candidate-yield and runtime audit; no cloud resources."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from decision_v10.dataset import load_pilot_state, pilot_count
from diverse_collection_v1.dataset import count as rare_count, load_state as load_rare
from league_v4.harness import observation as v4_observation
from decision_v10.harness import game_from_state
from prompt_v13.advisory import DEFAULT_SIMULATIONS, format_report, search


REPORT_PATH = Path(__file__).with_name("audit_report.json")


def _states():
    for index in range(pilot_count("test")):
        state = load_pilot_state(index, "test")
        if state["phase"] == "regular":
            yield "heldout_decision_test", state
    for split in ("train", "test"):
        for index in range(rare_count(split)):
            state = load_rare(index, split)
            if state["phase"] == "regular":
                yield f"witness_selected_{split}", state


def audit() -> dict:
    rows = []
    for source, state in _states():
        start = time.perf_counter()
        report = search(state)
        seconds = time.perf_counter() - start
        game = game_from_state(state)
        base = v4_observation(game, state["shot_index"])
        advisory = format_report(report)
        rows.append({
            "source": source, "scenario": state["scenario"],
            "task_id": state["id"], "state_sha256": state["state_sha256"],
            "simulations": report.simulations,
            "physics_failures": report.physics_failures,
            "local_search_seconds": round(seconds, 6),
            "prompt_extra_chars": len(advisory) + 1,
            "full_prompt_chars": len(base) + len(advisory) + 1,
            "called_pot_found": any(item.win or
                                    (not item.foul and item.called_pot)
                                    for item in report.pot),
            "effective_safety_found": any(item.safety_gain is not None and
                                          item.safety_gain > 0.05
                                          for item in report.safety),
            "positive_side_spin_found": any(item.spin_gain is not None and
                                            item.spin_gain > 0.01
                                            for item in report.spin),
        })
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["source"]].append(row)
    summary = {}
    for key, arm in buckets.items():
        summary[key] = {
            "states": len(arm),
            "called_pot_states": sum(row["called_pot_found"] for row in arm),
            "effective_safety_states": sum(row["effective_safety_found"]
                                           for row in arm),
            "positive_side_spin_states": sum(row["positive_side_spin_found"]
                                             for row in arm),
            "physics_failures": sum(row["physics_failures"] for row in arm),
            "mean_simulations": round(mean(row["simulations"] for row in arm), 3),
            "mean_local_seconds": round(mean(row["local_search_seconds"]
                                        for row in arm), 3),
            "max_local_seconds": round(max(row["local_search_seconds"]
                                       for row in arm), 3),
            "mean_prompt_extra_chars": round(mean(row["prompt_extra_chars"]
                                            for row in arm), 1),
            "max_full_prompt_chars": max(row["full_prompt_chars"] for row in arm),
        }
    return {
        "protocol": "local-public-state-search-advisory-v13",
        "max_simulations": DEFAULT_SIMULATIONS,
        "summary": summary, "rows": rows,
        "limitations": [
            "Search yield is not model utilization or a win-rate improvement.",
            "Access gains are geometric proxies, not full-game win probabilities.",
            "Local runtimes do not predict managed worker latency.",
            "Witness-selected rare states were preselected for feasible tactics.",
        ],
    }


if __name__ == "__main__":
    result = audit()
    REPORT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
