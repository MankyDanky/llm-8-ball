"""Replay private rare-shot witnesses and deterministic counterfactuals.

This is an offline signal check. It cannot establish that Qwen samples these
actions or that optimizing this reward improves full-game wins.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from diverse_collection_v1.dataset import HERE as V1_DIR, count, load_state
from diverse_collection_v2.reward import grade_response


REPORT = Path(__file__).with_name("offline_signal_report.json")


def _candidate(shot: dict, scenario: str) -> dict:
    alternative = {**shot}
    if scenario == "position":
        alternative["side_spin"] = 0.0
    else:
        alternative["angle_deg"] = (alternative["angle_deg"] + 12.0) % 360
    return alternative


def audit() -> dict:
    witnesses = json.loads((V1_DIR / "selection_witnesses.json").read_text())
    lookup = {(row["split"], row["state_sha256"]): row for row in witnesses}
    rows = []
    for split in ("train", "test"):
        for task_id in range(count(split)):
            state = load_state(task_id, split)
            scenario = state["scenario"]
            if scenario == "break":
                continue
            witness = lookup[(split, state["state_sha256"])]
            if witness["scenario"] != scenario:
                raise ValueError("Witness scenario differs from frozen state")
            primary = grade_response(json.dumps(witness["shot"]), state)
            counterfactual = grade_response(
                json.dumps(_candidate(witness["shot"], scenario)), state)
            if not primary.schema_valid or not counterfactual.schema_valid:
                raise ValueError("A frozen witness or counterfactual is invalid")
            if primary.event is None or counterfactual.event is None:
                raise ValueError("A frozen witness was not physically replayed")
            rows.append({"split": split, "task_id": task_id,
                         "state_sha256": state["state_sha256"],
                         "scenario": scenario,
                         "witness_reward": primary.reward,
                         "counterfactual_reward": counterfactual.reward,
                         "delta": round(primary.reward - counterfactual.reward, 6),
                         "witness_kind": primary.kind,
                         "counterfactual_kind": counterfactual.kind,
                         "witness_metrics": primary.metrics,
                         "counterfactual_metrics": counterfactual.metrics})
    summary = {}
    for scenario in ("safety", "position"):
        arm = [row for row in rows if row["scenario"] == scenario]
        deltas = [row["delta"] for row in arm]
        summary[scenario] = {
            "states": len(arm),
            "witness_mean": round(mean(row["witness_reward"] for row in arm), 6),
            "counterfactual_mean": round(mean(row["counterfactual_reward"] for row in arm), 6),
            "mean_delta": round(mean(deltas), 6),
            "witness_better": sum(delta > 0 for delta in deltas),
            "witness_tied": sum(delta == 0 for delta in deltas),
            "counterfactual_better": sum(delta < 0 for delta in deltas),
            "witness_kinds": dict(Counter(row["witness_kind"] for row in arm)),
            "counterfactual_kinds": dict(Counter(row["counterfactual_kind"] for row in arm)),
        }
    return {"protocol": "offline-dense-reward-signal-v2",
            "position_counterfactual": "same shot with side_spin=0",
            "safety_counterfactual": "same shot with angle+12deg",
            "summary": summary, "rows": rows,
            "limitations": [
                "Selected witness tables are not representative of all games.",
                "Counterfactuals are deterministic, not Qwen model samples.",
                "Next-pot opportunity is a geometric proxy, not full-game win probability.",
            ]}


if __name__ == "__main__":
    result = audit()
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
