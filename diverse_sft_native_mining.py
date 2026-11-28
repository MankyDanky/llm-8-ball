"""Read-only audit of rare-action examples in one-shot native training runs.

This script inspects Trajectory data and writes only a local report. It does
not create datasets, training runs, evaluations, or Trajectory events.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trajectory import Client


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "diverse_sft_native_mining.json"
RUN_ID = "trn_fbef1751165a44ce9f1b6a61fcdc2031"
BREAK_WIN_REWARDS = {0.92, 0.95}
POT_WIN_REWARD = 1.0


def _pick(items: list, count: int, label: str) -> list:
    return sorted(items, key=lambda item: hashlib.sha256(
        f"diverse-sft-mining-v1:{label}:{item.trajectory_id}".encode()
    ).hexdigest())[:count]


def _last_object(raw: str) -> dict:
    decoder = json.JSONDecoder()
    try:
        result = decoder.decode(raw.strip())
        if isinstance(result, dict):
            return result
    except ValueError:
        pass
    candidates = []
    for pos, char in enumerate(raw):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[pos:])
            if isinstance(value, dict):
                candidates.append(value)
        except ValueError:
            continue
    if not candidates:
        raise ValueError("No complete JSON action in model response")
    return candidates[-1]


def main() -> None:
    client = Client()
    run = client.rl.runs.retrieve(RUN_ID)
    if run.status != "cancelled":
        raise ValueError("Expected the historical cancelled decision-v11 run")
    attempts = list(client.trajectories.list(training_run_id=RUN_ID, limit=200))
    graded = [item for item in attempts if item.termination_reason == "ENV_DONE"
              and item.reward is not None]
    rewards = Counter(float(item.reward) for item in graded)
    # The decision-v11 source score is exactly 0.025 for a losing legal safety
    # and 0.925 for a winning one; absence of both proves no scored safeties.
    if any(item.reward not in {0, .01, .02, .025, .05, .1, .91, .92,
                               .925, .95, 1.0} for item in graded):
        raise ValueError("Unexpected decision-v11 native reward bucket")
    breaks = [item for item in graded if item.reward in BREAK_WIN_REWARDS]
    pot_winners = [item for item in graded if item.reward == POT_WIN_REWARD]
    others = [item for item in graded if item.reward > 0 and item.reward not in
              BREAK_WIN_REWARDS | {POT_WIN_REWARD}]
    samples = {"all_winning_breaks": breaks,
               "winning_pot_sample": _pick(pot_winners, 120, "pot"),
               "other_shot_sample": _pick(others, 120, "other")}

    def inspect(item):
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        if len(detail.steps or []) != 1 or not detail.steps[0].messages:
            raise ValueError(f"Missing one-shot model response: {item.trajectory_id}")
        shot = _last_object(detail.steps[0].messages[-1].content)
        grade = json.loads(detail.reward_components[0].explanation)
        if grade.get("reward") != item.reward:
            raise ValueError("Native reward explanation mismatch")
        if (grade.get("schema_valid") and
                shot.get("intent") not in {"pot", "safety", "break"}):
            raise ValueError("Unexpected valid shot intent")
        return {"id": item.trajectory_id, "task_id": item.task_id,
                "reward": item.reward, "shot": shot,
                "kind": grade.get("reward_details", {}).get("kind"),
                "schema_valid": grade.get("schema_valid"),
                "foul": (grade.get("first_event") or {}).get("foul")}

    sample_reports = {}
    for label, items in samples.items():
        with ThreadPoolExecutor(max_workers=6) as workers:
            rows = list(workers.map(inspect, items))
        valid = [row for row in rows if row["schema_valid"]]
        numeric = lambda key: [float(row["shot"][key]) for row in valid]
        sample_reports[label] = {
            "sample_size": len(rows), "valid_count": len(valid),
            "distinct_task_ids": len({row["task_id"] for row in rows}),
            "intents": dict(Counter(row["shot"].get("intent") for row in rows)),
            "native_kinds": dict(Counter(row["kind"] for row in rows)),
            "nonzero_side_spin": sum(value != 0 for value in numeric("side_spin")),
            "nonzero_top_spin": sum(value != 0 for value in numeric("top_spin")),
            "nonzero_elevation": sum(value != 0 for value in numeric("elevation_deg")),
            "power_range": [min(numeric("power")), max(numeric("power"))]
                           if valid else None,
            "rows": [{"trajectory_id": row["id"], "task_id": row["task_id"],
                      "reward": row["reward"], "intent": row["shot"].get("intent"),
                      "power": row["shot"].get("power"),
                      "side_spin": row["shot"].get("side_spin"),
                      "top_spin": row["shot"].get("top_spin"),
                      "elevation_deg": row["shot"].get("elevation_deg"),
                      "kind": row["kind"], "foul": row["foul"]}
                     for row in rows],
        }
        print(label, {key: value for key, value in sample_reports[label].items()
                      if key != "rows"}, flush=True)
    report = {
        "run_id": RUN_ID, "bench_id": run.bench_id, "run_status": run.status,
        "native_attempts": len(attempts), "native_graded_env_done": len(graded),
        "native_endings": dict(Counter(item.termination_reason for item in attempts)),
        "native_reward_buckets": {str(key): value for key, value in sorted(rewards.items())},
        "exact_scored_safety_count": rewards[0.025] + rewards[0.925],
        "winning_break_count": len(breaks),
        "winning_break_distinct_task_ids": len({item.task_id for item in breaks}),
        "samples": sample_reports,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("report", OUTPUT)


if __name__ == "__main__":
    main()
