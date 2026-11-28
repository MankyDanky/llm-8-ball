"""Read-only summary of Trajectory v3 shot evaluation runs.

Usage: .venv/bin/python analysis_v3.py evr_... [evr_...]
The run's reward component is the source of shot diagnostics. No resources are
created, and no model calls are made.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from trajectory import Client


COMPONENT = "v3_shot_reward"
PHASE_PATTERN = re.compile(r"\bPhase\s*[:=]\s*(break|regular)\b", re.IGNORECASE)


def _phase_from_prompt(client: Client, trajectory_id: str) -> str:
    """Recover the phase for invalid shots, whose reward has no intent field."""
    for step in client.trajectories.steps.list(trajectory_id, limit=1):
        for message in step.messages:
            if message.role == "user":
                match = PHASE_PATTERN.search(message.content or "")
                if match:
                    return match.group(1).lower()
        break
    return "unknown"


def _read_trajectory(client: Client, item) -> dict:
    trajectory = client.trajectories.retrieve(
        item.trajectory_id, include_reward_components=True)
    component = next(
        (part for part in trajectory.reward_components or [] if part.name == COMPONENT),
        None,
    )
    details = {}
    if component and component.explanation:
        try:
            details = json.loads(component.explanation)
        except json.JSONDecodeError:
            details = {"unparseable_explanation": component.explanation[:160]}
    phase = details.get("phase")
    if phase not in {"break", "regular"}:
        phase = "break" if details.get("intent") == "break" else None
    if phase is None:
        phase = _phase_from_prompt(client, item.trajectory_id)
    return {
        "trajectory_id": item.trajectory_id,
        "task_id": item.task_id,
        "reward": item.reward,
        "termination_reason": trajectory.termination_reason,
        "details": details,
        "phase": phase,
        "has_component": component is not None,
    }


def _metrics(rows: list[dict]) -> dict:
    rewards = [row["reward"] for row in rows]
    details = [row["details"] for row in rows]
    valid = [item for item in details if item.get("schema_valid") is True]
    actions = [item["action"] for item in valid if isinstance(item.get("action"), dict)]
    by_phase = defaultdict(list)
    for row in rows:
        by_phase[row["phase"]].append(row)

    def phase_metrics(items: list[dict]) -> dict:
        diagnostics = [row["details"] for row in items]
        return {
            "n": len(items),
            "mean_score": round(mean(row["reward"] for row in items), 6),
            "schema_valid": sum(d.get("schema_valid") is True for d in diagnostics),
            "fouls": sum(d.get("foul") is True for d in diagnostics),
            "scratches": sum(d.get("scratch") is True for d in diagnostics),
            "early_or_fouled_eights": sum(d.get("terminal_loss") is True
                                          for d in diagnostics),
            "called_pots": sum(d.get("called_pot") is True for d in diagnostics),
            "legal_called_pots": sum(d.get("called_pot") is True and
                                      d.get("foul") is False for d in diagnostics),
            "wins": sum(d.get("terminal_win") is True for d in diagnostics),
            "reward_kinds": dict(Counter(d.get("reward_kind", "unknown") for d in diagnostics)),
        }

    return {
        "n_scored": len(rows),
        "mean_score": round(mean(rewards), 6) if rewards else None,
        "schema_valid": len(valid),
        "fouls": sum(item.get("foul") is True for item in valid),
        "scratches": sum(item.get("scratch") is True for item in valid),
        "early_or_fouled_eights": sum(item.get("terminal_loss") is True
                                      for item in valid),
        "called_pots": sum(item.get("called_pot") is True for item in valid),
        "legal_called_pots": sum(item.get("called_pot") is True and
                                 item.get("foul") is False for item in valid),
        "n_with_reward_component": sum(row["has_component"] for row in rows),
        "missing_reward_components": sum(not row["has_component"] for row in rows),
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows)),
        "by_phase": {phase: phase_metrics(items) for phase, items in sorted(by_phase.items())},
        "intent_counts": dict(Counter(item.get("intent", "unknown") for item in details)),
        "action_usage": {
            "n_actions": len(actions),
            "pot_calls": sum("call_ball" in action and "call_pocket" in action
                             for action in actions),
            "cue_placements": sum("cue_x" in action and "cue_y" in action
                                  for action in actions),
            "nonzero_side_spin": sum(abs(action.get("side_spin", 0)) > 1e-9
                                     for action in actions),
            "nonzero_top_spin": sum(abs(action.get("top_spin", 0)) > 1e-9
                                    for action in actions),
            "nonzero_elevation": sum(abs(action.get("elevation_deg", 0)) > 1e-9
                                     for action in actions),
        },
        "invalid_examples": [
            {"trajectory_id": row["trajectory_id"], "phase": row["phase"],
             "reason": row["details"].get("invalid_action")}
            for row in rows if row["details"].get("schema_valid") is False
        ][:5],
    }


def read_run(client: Client, run_id: str, workers: int = 8) -> tuple[dict, list[dict]]:
    run = client.evals.runs.retrieve(run_id)
    progress = client.evals.runs.progress(run_id)
    task_indices = {}
    for task in client.specs.tasks.list(run.bench_id, split="test", limit=200):
        match = re.search(r"-test-(\d+)$", task.label)
        if match:
            task_indices[task.task_id] = int(match.group(1))
    items = list(client.evals.rewards.list_trajectory_rewards(run_id))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda item: _read_trajectory(client, item), items))
    for row in rows:
        row["test_index"] = task_indices.get(row["task_id"])
    summary = {
        "run_id": run_id,
        "status": run.status,
        "total_rollouts": progress.total_rollouts,
        "failed_rollouts": progress.live.failed_rollouts if progress.live else None,
        "remaining_rollouts": progress.remaining_rollouts,
        "bench_id": run.bench_id,
        "parent_checkpoint_id": run.parent_checkpoint_id,
        "mapped_test_indices": sum(row["test_index"] is not None for row in rows),
        **_metrics(rows),
    }
    return summary, rows


def paired_comparison(left_id: str, left: list[dict],
                      right_id: str, right: list[dict],
                      phase: str | None = None) -> dict:
    """Compare two models on the same scored task IDs with a task bootstrap."""
    if phase is not None:
        left = [row for row in left if row["phase"] == phase]
        right = [row for row in right if row["phase"] == phase]
    # Benchmark task IDs change across spec revisions. V3/V4 preserved each test
    # record byte-for-byte, so their task-label suffix gives the paired position.
    def key(row: dict):
        return row["test_index"] if row.get("test_index") is not None else row["task_id"]

    left_scores = {key(row): row["reward"] for row in left}
    right_scores = {key(row): row["reward"] for row in right}
    task_ids = sorted(left_scores.keys() & right_scores.keys())
    differences = [left_scores[task_id] - right_scores[task_id]
                   for task_id in task_ids]
    if not differences:
        return {"left_run_id": left_id, "right_run_id": right_id,
                "phase": phase or "all", "paired_n": 0}
    rng = random.Random(20261125)
    bootstrap = sorted(mean(rng.choices(differences, k=len(differences)))
                       for _ in range(5000))
    return {
        "left_run_id": left_id,
        "right_run_id": right_id,
        "phase": phase or "all",
        "paired_n": len(differences),
        "mean_score_difference": round(mean(differences), 6),
        "task_bootstrap_95_percent_interval": [round(bootstrap[125], 6),
                                               round(bootstrap[4874], 6)],
        "left_better": sum(diff > 0 for diff in differences),
        "ties": sum(diff == 0 for diff in differences),
        "right_better": sum(diff < 0 for diff in differences),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+", help="Trajectory evaluation run IDs")
    parser.add_argument("--workers", type=int, default=8,
                        help="Maximum concurrent read requests (default: 8)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    client = Client()
    runs = [read_run(client, run_id, args.workers) for run_id in args.run_ids]
    for summary, _ in runs:
        print(json.dumps(summary, indent=2))
    if len(runs) > 1:
        first, first_rows = runs[0]
        for other, other_rows in runs[1:]:
            for phase in (None, "regular", "break"):
                comparison = paired_comparison(first["run_id"], first_rows,
                                               other["run_id"], other_rows, phase)
                print(json.dumps({"paired_comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
