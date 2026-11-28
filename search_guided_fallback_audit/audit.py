"""Read-only, reproducible counterfactual audit of a possible 8-ball reward.

Reuses the completed, pinned decision-v11 temperature-1.0 calibration. The
only remote calls retrieve its native grades and model responses. Each unique
valid first shot is then replayed in a temporary guarded runtime under fixed
search8 and search24 continuations. This script never uploads or trains.

    uv run python -m search_guided_fallback_audit.audit
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import ORG, checked_client
from decision_v12.packaging import stage_runtime as stage_v12_runtime
from decision_v12_counterfactual import audit_sample, require_complete_run

from .worker import canonical_json


SOURCE_EVAL_ID = "evr_0527dabadbf44c0c871afdc8d0e27c87"
REPORT_PATH = Path(__file__).with_name("report.json")
MATERIAL_SPAN = 0.02
MEASURES = ("source_reward", "search8_win", "search24_win",
            "ensemble_win", "transition_quality_v9", "combined_80_20")


def read_native_samples(client: Client) -> tuple[object, list[dict]]:
    """Require all 120 true native grades before reading actor turns."""
    run, task_map, items = require_complete_run(client, SOURCE_EVAL_ID)
    if run.options.temperature != 1.0:
        raise RuntimeError("Counterfactual source is not the pinned temperature-1.0 run")
    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(
            lambda item: audit_sample(client, item, task_map[item.task_id]), items))
    rows.sort(key=lambda row: (row["index"], row["trajectory_id"]))
    if len(rows) != 120 or not math.isclose(
            mean(row["reward_v11"] for row in rows), run.reward_mean,
            abs_tol=1e-5):
        raise RuntimeError("Native grade count or mean differs from Trajectory")
    return run, rows


def unique_valid_samples(rows: list[dict]) -> list[dict]:
    """One physical replay per distinct action, retaining native identity."""
    unique = {}
    native_events = {}
    for row in rows:
        if not row["schema_valid"]:
            continue
        key = (row["index"], row["canonical_action"])
        event = canonical_json(row["first_event_v11"])
        if key in native_events and native_events[key] != event:
            raise RuntimeError("Same canonical shot has two native first events")
        native_events[key] = event
        unique.setdefault(key, {
            "trajectory_id": row["trajectory_id"], "index": row["index"],
            "raw": row["raw"], "canonical_action": row["canonical_action"],
        })
    return list(unique.values())


def replay_in_pinned_runtime(rows: list[dict]) -> list[dict]:
    """Use a temporary copy of v11/v12's pinned guarded runtime."""
    if not rows:
        return []
    with tempfile.TemporaryDirectory(prefix="pool-search-fallback-audit-") as directory:
        root = stage_v12_runtime(directory)
        package = root / "search_guided_fallback_audit"
        package.mkdir()
        here = Path(__file__).parent
        shutil.copy2(here / "__init__.py", package / "__init__.py")
        shutil.copy2(here / "worker.py", package / "worker.py")
        env = os.environ | {
            "PYTHONPATH": f"{root}:{root / 'physics_v2'}",
            "NUMBA_CPU_NAME": "generic",
            "NUMBA_CACHE_DIR": str(root / ".numba-cache"),
        }
        result = subprocess.run(
            [sys.executable, "-m", "search_guided_fallback_audit.worker"],
            input=json.dumps(rows, separators=(",", ":")),
            text=True, capture_output=True, cwd=root, env=env,
            timeout=300, check=False,
        )
    if result.returncode != 0:
        raise RuntimeError("Counterfactual worker failed: " + result.stderr[-3000:])
    try:
        replayed = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("Counterfactual worker returned non-JSON") from exc
    if not isinstance(replayed, list) or len(replayed) != len(rows):
        raise RuntimeError("Counterfactual worker returned incomplete results")
    return replayed


def attach_replays(rows: list[dict], replayed: list[dict]) -> None:
    """Fail closed unless every counterfactual has exact first-event parity."""
    expected = {(row["index"], row["canonical_action"]): row
                for row in rows if row["schema_valid"]}
    seen = set()
    for replay in replayed:
        key = (replay.get("index"), replay.get("canonical_action"))
        if key not in expected or key in seen:
            raise RuntimeError("Missing, duplicate, or foreign replay action")
        seen.add(key)
        original = expected[key]
        if (replay.get("state_sha256") != original["state_sha256"]
                or canonical_json(replay.get("first_event")) !=
                canonical_json(original["first_event_v11"])):
            raise RuntimeError("Guarded first-shot replay differs from native physics")
        for name in MEASURES[1:]:
            value = replay.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise RuntimeError(f"Counterfactual {name} is not a bounded reward")
        if (replay["ensemble_win"] !=
                (replay["search8_win"] + replay["search24_win"]) / 2
                or not math.isclose(replay["combined_80_20"],
                                    0.8 * replay["ensemble_win"]
                                    + 0.2 * replay["transition_quality_v9"],
                                    abs_tol=1e-6)):
            raise RuntimeError("Counterfactual reward formula differs")
        for row in rows:
            if row["schema_valid"] and (row["index"], row["canonical_action"]) == key:
                for name in MEASURES[1:]:
                    row[name] = replay[name]
    if seen != set(expected):
        raise RuntimeError("Some valid actor actions were not replayed")
    for row in rows:
        row["source_reward"] = row["reward_v11"]
        if not row["schema_valid"]:
            for name in MEASURES[1:]:
                row[name] = 0.0


def pairwise_agreement(groups: dict[int, list[dict]], measure: str) -> dict:
    """Compare reward ordering with the independent frozen-step49 winner."""
    concordant = discordant = tied = 0
    for state_rows in groups.values():
        for x in state_rows:
            for y in state_rows:
                if (x["schema_valid"] and y["schema_valid"]
                        and x["canonical_action"] != y["canonical_action"]
                        and x["outcome"] > y["outcome"]):
                    if x[measure] > y[measure] + 1e-9:
                        concordant += 1
                    elif y[measure] > x[measure] + 1e-9:
                        discordant += 1
                    else:
                        tied += 1
    count = concordant + discordant + tied
    return {"action_pairs_with_different_source_winners": count,
            "concordant": concordant, "discordant": discordant,
            "tied": tied,
            "tie_half_agreement": round((concordant + tied / 2) / count, 6)
            if count else None}


def summarize(rows: list[dict], *, states: int = 15, repeats: int = 8) -> dict:
    """Measure valid, distinct-action signal without using any cloud grader."""
    groups = defaultdict(list)
    for row in rows:
        if not all(name in row for name in MEASURES):
            raise RuntimeError("Missing counterfactual score")
        groups[row["index"]].append(row)
    if set(groups) != set(range(states)) or any(len(v) != repeats for v in groups.values()):
        raise RuntimeError("Counterfactual source has missing or duplicate state repeats")
    per_state = []
    same_action_disagreements = 0
    for index, state_rows in sorted(groups.items()):
        valid = [row for row in state_rows if row["schema_valid"]]
        actions = defaultdict(list)
        for row in valid:
            actions[row["canonical_action"]].append(row)
        same_action_disagreements += sum(
            len({row["outcome"] for row in action_rows}) > 1
            for action_rows in actions.values())
        if len({row["scenario"] for row in state_rows}) != 1:
            raise RuntimeError("One source state has multiple scenarios")
        spans = {
            name: round(max(row[name] for row in valid) - min(row[name] for row in valid), 6)
            if len(actions) >= 2 else 0.0 for name in MEASURES
        }
        per_state.append({
            "state_index": index, "scenario": state_rows[0]["scenario"],
            "valid_samples": len(valid), "unique_valid_actions": len(actions),
            "spans_among_valid_distinct_actions": spans,
        })
    metrics = {}
    for name in MEASURES:
        spans = [row["spans_among_valid_distinct_actions"][name]
                 for row in per_state]
        metrics[name] = {
            "states_with_any_variation": sum(span > 1e-9 for span in spans),
            "states_with_material_variation": sum(
                span >= MATERIAL_SPAN for span in spans),
            "mean_state_span": round(mean(spans), 6),
            "source_winner_pairwise_agreement": pairwise_agreement(groups, name),
        }
    return {
        "native_samples": len(rows), "states": states,
        "repeats_per_state": repeats,
        "valid_samples": sum(row["schema_valid"] for row in rows),
        "unique_valid_state_actions": sum(row["unique_valid_actions"] for row in per_state),
        "same_action_source_outcome_disagreements": same_action_disagreements,
        "material_span_threshold": MATERIAL_SPAN,
        "metrics": metrics,
        "ensemble_passes_8_of_15_variation_screen":
            metrics["ensemble_win"]["states_with_material_variation"] >= 8,
        "per_state": per_state,
    }


def analyze(client: Client) -> dict:
    run, rows = read_native_samples(client)
    unique = unique_valid_samples(rows)
    attach_replays(rows, replay_in_pinned_runtime(unique))
    return {
        "protocol": "search8-search24-one-shot-counterfactual-v1",
        "source_run_id": SOURCE_EVAL_ID,
        "source_url": PlatformLinks(ORG).evaluation(SOURCE_EVAL_ID),
        "source_bench_id": run.bench_id,
        "source_checkpoint_id": run.parent_checkpoint_id,
        "source_temperature": run.options.temperature,
        "interpretation": (
            "Read-only counterfactual on existing model shots. The first shot was "
            "replayed through pinned guarded physics; both continuations are "
            "fixed search policies. Correlation with a separate frozen-step49 "
            "completion is descriptive, not a trained-model result."),
        **summarize(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    report = analyze(checked_client())
    serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output.exists() and args.output.read_text() != serialized:
        raise RuntimeError(f"Existing report differs: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized)
    print(json.dumps({"report": str(args.output),
                      "native_samples": report["native_samples"],
                      "unique_actions": report["unique_valid_state_actions"],
                      "ensemble_material_states": report["metrics"]["ensemble_win"]["states_with_material_variation"],
                      "screen_pass": report["ensemble_passes_8_of_15_variation_screen"]}))


if __name__ == "__main__":
    main()
