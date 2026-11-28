"""Offline v18 fixed-prompt screen planning and resumable native-row audit.

There are intentionally no cloud-write commands. Export native trajectory
records to JSONL after a separately authorized and wallet-guarded evaluation.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from decimal import Decimal, InvalidOperation
from multiprocessing import get_context
from pathlib import Path

from diverse_collection_v18_signal.manifest import (EXPECTED_MANIFEST_SHA256,
                                                    SAMPLES_PER_PROMPT, manifest,
                                                    rows_for)
from diverse_collection_v18_signal.packaging import runtime_digest, stage_runtime
from diverse_collection_v18_signal.protocol import PROFILES
from diverse_collection_v18_signal.report import (replay_native_record,
                                                  signal_summary)
from diverse_collection_v18_signal.spec import (build_spec, evaluation_options,
                                                evaluation_selection)


ROOT = Path(__file__).resolve().parent
CAPS = {"full1608": Decimal("5"), "fallback640": Decimal("2")}
MAX_OBSERVED_UNIT_CREDITS = Decimal("0.0009473119166666666")
PRICE_PAD = Decimal("3")
SETUP_MARGIN_CREDITS = Decimal("0.10")
AUDIT_PERSIST_BATCH = 32
AUDIT_REPLAY_WORKERS = 4
AUDIT_PARALLEL_MIN_ROWS = 8


def budget_preflight(mode: str, unit_credits: Decimal = MAX_OBSERVED_UNIT_CREDITS,
                     *, diagnostic_shots: int = 0) -> dict:
    if mode not in CAPS or not unit_credits.is_finite() or unit_credits <= 0:
        raise ValueError("Invalid screen mode or diagnostic credit unit")
    if type(diagnostic_shots) is not int or diagnostic_shots < 0:
        raise ValueError("Invalid diagnostic shot count")
    shots = len(rows_for(mode)) * SAMPLES_PER_PROMPT
    projection = (shots + diagnostic_shots) * unit_credits * PRICE_PAD + \
        SETUP_MARGIN_CREDITS
    if projection > CAPS[mode]:
        raise ValueError(f"Hard planning preflight failed: {projection} > {CAPS[mode]} credits")
    return {"native_shots": shots, "diagnostic_shots": diagnostic_shots,
            "max_observed_diagnostic_unit_credits": str(unit_credits),
            "price_pad": str(PRICE_PAD), "setup_margin_credits": str(SETUP_MARGIN_CREDITS),
            "projected_ceiling_credits": str(projection),
            "planning_hold_credits": str(CAPS[mode]),
            "provider_dollar_autostop": False}


def state_path(mode: str, profile: str) -> Path:
    if mode not in CAPS or profile not in PROFILES:
        raise ValueError("Unknown v18 screen identity")
    return ROOT / f".trajectory-v18-signal-{mode}-{profile}-offline-state.json"


def _identity(mode: str, profile: str) -> dict:
    return {"mode": mode, "profile": profile,
            "manifest_sha256": EXPECTED_MANIFEST_SHA256,
            "spec_name": build_spec(mode, profile).name,
            "samples_per_fixed_prompt": SAMPLES_PER_PROMPT}


def _read(mode: str, profile: str) -> dict:
    path = state_path(mode, profile)
    expected = _identity(mode, profile)
    saved = json.loads(path.read_text()) if path.exists() else {**expected, "rows": {}}
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Offline audit state identity differs from pinned spec")
    if not isinstance(saved.get("rows"), dict):
        raise ValueError("Offline audit rows are malformed")
    saved.setdefault("record_sha256_by_id", {})
    digests = saved["record_sha256_by_id"]
    if not isinstance(digests, dict) or not set(digests) <= set(saved["rows"]) or \
            any(not isinstance(value, str) or len(value) != 64
                for value in digests.values()):
        raise ValueError("Offline audit native-record digests are malformed")
    return saved


def _write(mode: str, profile: str, saved: dict) -> None:
    path = state_path(mode, profile)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


@contextmanager
def _lock(mode: str, profile: str):
    with state_path(mode, profile).with_suffix(".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def plan(mode: str, profile: str, unit_credits: Decimal = MAX_OBSERVED_UNIT_CREDITS) -> dict:
    budget = budget_preflight(mode, unit_credits,
                              diagnostic_shots=4 if mode == "full1608" else 0)
    spec = build_spec(mode, profile)
    if any(not 1 <= len(tag) <= 64 for task in spec.tasks for tag in task.tags):
        raise ValueError("Trajectory tag length exceeds limit")
    with tempfile.TemporaryDirectory(prefix="pool-v18-screen-plan-") as folder:
        digest = runtime_digest(stage_runtime(folder))
    rows = rows_for(mode)
    return {**_identity(mode, profile), "runtime_sha256": digest,
            "native_shots": budget["native_shots"],
            "prompt_groups": len(rows), "splits": dict(Counter(row["split"] for row in rows)),
            "buckets": dict(Counter(row["bucket"] for row in rows)),
            "per_stratum": {scenario: dict(Counter(
                row["split"] for row in rows if row["scenario"] == scenario))
                for scenario in sorted({row["scenario"] for row in rows})},
            "evaluation_options": evaluation_options(mode),
            "evaluation_selection": evaluation_selection(mode),
            "budget": budget,
            "nominations_pending_mining": manifest()["nominations_pending_mining"],
            "v17_live_protocol_choice_pending": manifest()["v17_live_protocol_pending"],
            "requires_fresh_wallet_and_separate_hold_before_paid_submission": True,
            "fallback_is_exploratory_only": mode == "fallback640",
            "no_cloud_resource_created": True}


def ingest(path: Path, mode: str, profile: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    added = 0
    dirty = 0
    with _lock(mode, profile):
        saved = _read(mode, profile)
        pending = []
        queued_sha_by_id = {}
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    tid = record["trajectory_id"]
                    native_sha = hashlib.sha256(json.dumps(
                        record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    prior_sha = saved["record_sha256_by_id"].get(tid)
                    if prior_sha is not None:
                        if prior_sha != native_sha:
                            raise ValueError(f"Trajectory {tid} changed on resume")
                        continue
                    queued_sha = queued_sha_by_id.get(tid)
                    if queued_sha is not None:
                        if queued_sha != native_sha:
                            raise ValueError(f"Trajectory {tid} changed on resume")
                        continue
                except Exception as exc:
                    raise ValueError(f"Cannot replay native JSONL line {line_number}: {exc}") from exc
                queued_sha_by_id[tid] = native_sha
                pending.append((line_number, tid, native_sha, record))
        with ExitStack() as stack:
            if len(pending) >= AUDIT_PARALLEL_MIN_ROWS:
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=AUDIT_REPLAY_WORKERS,
                    mp_context=get_context("spawn")))
                replayed = iter(pool.map(replay_native_record,
                                         (item[3] for item in pending), chunksize=1))
            else:
                replayed = map(replay_native_record,
                               (item[3] for item in pending))
            for line_number, tid, native_sha, _record in pending:
                try:
                    row = next(replayed)
                except Exception as exc:
                    raise ValueError(f"Cannot replay native JSONL line {line_number}: {exc}") from exc
                if row["mode"] != mode or row["profile"] != profile:
                    raise ValueError("Mixed screen identity in native export")
                if row["trajectory_id"] != tid:
                    raise ValueError("Replayed trajectory ID differs from native record")
                if tid in saved["rows"]:
                    if saved["rows"][tid] != row:
                        raise ValueError(f"Trajectory {tid} changed on resume")
                else:
                    saved["rows"][tid] = row
                    added += 1
                saved["record_sha256_by_id"][tid] = native_sha
                dirty += 1
                if dirty % AUDIT_PERSIST_BATCH == 0:
                    _write(mode, profile, saved)
        if dirty % AUDIT_PERSIST_BATCH:
            _write(mode, profile, saved)
    return {"added": added, "stored": len(saved["rows"]),
            "expected": len(rows_for(mode)) * SAMPLES_PER_PROMPT,
            "offline_only": True}


def status(mode: str, profile: str) -> dict:
    saved = _read(mode, profile)
    rows = list(saved["rows"].values())
    groups = Counter((row["split"], row["source"], row["source_task_id"])
                     for row in rows)
    if any(count > SAMPLES_PER_PROMPT for count in groups.values()):
        raise ValueError("More than eight native samples for one fixed prompt")
    return {"stored_native_rows": len(rows),
            "expected_native_rows": len(rows_for(mode)) * SAMPLES_PER_PROMPT,
            "complete_prompt_groups": sum(count == SAMPLES_PER_PROMPT
                                          for count in groups.values()),
            "expected_prompt_groups": len(rows_for(mode)),
            "fully_replayed": len(rows) == len(rows_for(mode)) * SAMPLES_PER_PROMPT,
            "offline_only": True}


def report(mode: str, profile: str) -> dict:
    saved = _read(mode, profile)
    return {**_identity(mode, profile),
            "summary": signal_summary(list(saved["rows"].values()), mode, profile)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "ingest", "status", "report"))
    parser.add_argument("--mode", choices=tuple(CAPS), required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--unit-credits", default=str(MAX_OBSERVED_UNIT_CREDITS))
    parser.add_argument("--native-jsonl", type=Path)
    args = parser.parse_args()
    try:
        unit = Decimal(args.unit_credits)
    except InvalidOperation as exc:
        raise ValueError("Invalid diagnostic credit unit") from exc
    if args.command == "plan":
        result = plan(args.mode, args.profile, unit)
    elif args.command == "ingest":
        if args.native_jsonl is None:
            parser.error("ingest requires --native-jsonl")
        result = ingest(args.native_jsonl, args.mode, args.profile)
    elif args.command == "status":
        result = status(args.mode, args.profile)
    else:
        result = report(args.mode, args.profile)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
