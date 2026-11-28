"""Reproduce the local league-v4 open-table hint-coverage audit.

This reads frozen decision-v10 training states only. It does not call a model,
alter the playable prompt, or access Trajectory.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from decision_v10.dataset import load_pilot_state, pilot_count
from physics_v2.engine import legal_targets, valid_cue_position
from physics_v3.planner import build_hints
from physics_v3.prompt import render_prompt as current_prompt
from prompt_v12.coverage import render_prompt as coverage_prompt, select_hints


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report() -> dict:
    open_rows: list[dict] = []
    bih_states = 0
    bih_hints = 0
    bih_hints_without_cue = 0
    bih_hints_with_invalid_cue = 0
    for index in range(pilot_count("train")):
        task = load_pilot_state(index, "train")
        if task["phase"] != "regular":
            continue
        original_hints = build_hints(task)
        if task["placement"] != "none":
            bih_states += 1
            bih_hints += len(original_hints)
            bih_hints_without_cue += sum("cue_x" not in row for row in original_hints)
            bih_hints_with_invalid_cue += sum(
                "cue_x" in row and not valid_cue_position(task, row["cue_x"], row["cue_y"])
                for row in original_hints
            )
        if task["group"] != "open":
            continue
        targets = legal_targets(task)
        original_covered = {hint["ball"] for hint in original_hints}
        replacement = select_hints(task)
        if {hint["ball"] for hint in replacement} != targets:
            raise ValueError(f"Coverage variant missed a legal ball in task {task['id']}")
        open_rows.append({
            "task_id": task["id"],
            "legal_balls": len(targets),
            "original_covered": len(original_covered),
            "original_omitted": len(targets - original_covered),
            "original_hint_rows": len(original_hints),
            "coverage_hint_rows": len(replacement),
            "original_chars": len(current_prompt(task)),
            "coverage_chars": len(coverage_prompt(task)),
        })
    if len(open_rows) != 100:
        raise ValueError(f"Expected 100 open-table train states, found {len(open_rows)}")
    differences = [row["coverage_chars"] - row["original_chars"] for row in open_rows]
    return {
        "source": "decision_v10 frozen train states; regular open-table subset",
        "source_sha256": {
            name: digest(ROOT / name) for name in (
                "decision_v10/dataset.py",
                "physics_v3/planner.py",
                "physics_v3/prompt.py",
                "prompt_v12/coverage.py",
            )
        },
        "open_table_states": len(open_rows),
        "states_with_omitted_legal_ball": sum(row["original_omitted"] > 0 for row in open_rows),
        "omitted_legal_ball_instances": sum(row["original_omitted"] for row in open_rows),
        "mean_omitted_balls_per_state": mean(row["original_omitted"] for row in open_rows),
        "legal_ball_counts": dict(sorted(Counter(row["legal_balls"] for row in open_rows).items())),
        "original_hint_ball_coverage_counts": dict(sorted(Counter(
            row["original_covered"] for row in open_rows).items())),
        "coverage_hint_row_counts": dict(sorted(Counter(
            row["coverage_hint_rows"] for row in open_rows).items())),
        "original_prompt_chars_mean": round(mean(row["original_chars"] for row in open_rows), 2),
        "coverage_prompt_chars_mean": round(mean(row["coverage_chars"] for row in open_rows), 2),
        "character_delta_mean": round(mean(differences), 2),
        "character_delta_min": min(differences),
        "character_delta_max": max(differences),
        "ball_in_hand_regular_states": bih_states,
        "ball_in_hand_original_hint_rows": bih_hints,
        "ball_in_hand_original_hint_rows_without_cue_position": bih_hints_without_cue,
        "ball_in_hand_original_hint_rows_with_invalid_suggested_cue_position": bih_hints_with_invalid_cue,
        "caveat": "Character lengths are not tokenizer counts; this audit measures representation coverage, not model skill.",
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
