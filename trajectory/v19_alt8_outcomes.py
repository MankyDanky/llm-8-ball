"""Offline independent-policy outcomes for the completed v18 native screen.

This is a read-only counterfactual over the fixed native first actions. It
does not change or relabel the original v18 screen or spend Trajectory credit.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from diverse_collection_v18_train.reward_alignment import (
    _alternate_task, _native_rows,
)
from diverse_collection_v5.selection import selected_state


ROOT = Path(__file__).resolve().parent
PROFILE = "pilot-v14-4096"
EVAL_ID = "evr_3b45c559a3d54d13a949568976b1ce94"
NATIVE = ROOT / f".trajectory-v18-full1608-{PROFILE}-native.jsonl"
OFFLINE = ROOT / f".trajectory-v18-signal-full1608-{PROFILE}-offline-state.json"
OUTPUT = ROOT / "v19_alt8_outcomes.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    records, strict = _native_rows(PROFILE, NATIVE, EVAL_ID)
    assert len(records) == len(strict) == 1608
    jobs = []
    outcomes: dict[str, dict | None] = {}
    for tid, row in sorted(strict.items()):
        if not row["schema_valid"] or row["first_shot_foul"] or \
                row["tactical_kind"] in {"legal_win", "foul_or_loss"}:
            outcomes[tid] = None
            continue
        state = selected_state(row["source"], row["source_task_id"], row["split"])
        if state["state_sha256"] != row["state_sha256"]:
            raise ValueError(f"Frozen physical state changed: {tid}")
        jobs.append((state, row))
    errors = []
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                             mp_context=get_context("spawn")) as pool:
        for index, (job, result) in enumerate(
                zip(jobs, pool.map(_alternate_task, jobs, chunksize=1)), 1):
            tid = job[1]["trajectory_id"]
            if result["winner"] is None or result["actor_win"] is None:
                errors.append({"trajectory_id": tid, "reason": "unfinished_40_shots"})
                continue
            outcomes[tid] = {
                "alternate_winner": result["winner"],
                "alternate_outcome": int(result["actor_win"]),
                "alternate_followup_shots": result["followup_shots"],
            }
            if index % 128 == 0:
                print(f"offline alt8 {index}/{len(jobs)}", flush=True)
    if errors or len(outcomes) != len(strict):
        raise ValueError(f"Offline alt8 regrade incomplete: {errors[:5]}")
    payload = {
        "version": "v19-offline-alt8-counterfactual-v1",
        "source_eval_id": EVAL_ID,
        "profile": PROFILE,
        "native_export_sha256": sha(NATIVE),
        "offline_state_sha256": sha(OFFLINE),
        "outcomes_by_trajectory_id": outcomes,
    }
    with tempfile.NamedTemporaryFile("w", dir=ROOT, prefix=".v19-alt8-",
                                     suffix=".tmp", delete=False) as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
        temp = Path(handle.name)
    os.replace(temp, OUTPUT)
    print(json.dumps({"output": str(OUTPUT), "outcomes": len(outcomes),
                      "continued": len(jobs), "errors": len(errors),
                      "native_export_sha256": payload["native_export_sha256"]},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
