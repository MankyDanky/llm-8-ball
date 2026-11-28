"""Read-only Trajectory audit of candidate one-shot SFT source runs.

Run with ``.venv/bin/python shot_sft_source_audit.py``. The script reads native
training trajectories and frozen local task files, then writes only its JSON
report. It does not create a Trajectory dataset or training run.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from difflib import unified_diff
from pathlib import Path

from trajectory import Client

from physics_v3.prompt import SYSTEM_PROMPT, render_prompt
from physics_v3.reward import grade_shot as grade_v3_shot
from physics_v3.schema import parse_shot
from physics_v8.guard import score as guarded_score, simulate as guarded_simulate


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "shot_sft_source_audit.json"
THRESHOLD = 0.78
GUARDED_REPLAY_SAMPLE = 120
V9_HELDOUT_EVAL = "evr_510b48b98d3b45b98d959d870c7dd51a"
SOURCES = {
    "v4": {
        "run_id": "trn_189a30e22e514d4585641b085ca1e786",
        "bench_id": "bm_c3a3af873c7342249af5543f97fc0d77",
        "tasks_file": ROOT / "physics_v4" / "tasks.jsonl",
    },
    "v9": {
        "run_id": "trn_06825c74102d42ea93bdbc4797f2df90",
        "bench_id": "bm_d49535d145e6476089df3d2bcb9ff03c",
        "tasks_file": ROOT / "physics_v6" / "tasks.jsonl",
    },
}


def _load_rows(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            split = row["split"]
            if row["id"] != len(rows[split]):
                raise ValueError(f"Nonconsecutive {path.name} {split} ID {row['id']}")
            rows[split].append(row)
    return rows


def _fingerprint(row: dict) -> str:
    packed = (row["phase"], row["placement"], row["group"],
              sorted((ball["id"], ball["x"], ball["y"])
                     for ball in row["balls"]))
    return hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest()


def _geometry(row: dict) -> str:
    # Ignore labels and rule metadata. This catches even differently labelled
    # copies of the same physical table, including old break-layout repeats.
    points = sorted((ball["x"], ball["y"]) for ball in row["balls"])
    return hashlib.sha256(json.dumps(points, separators=(",", ":")).encode()).hexdigest()


def _task_index_map(client: Client, *, bench_id: str, run_id: str) -> dict[str, int]:
    mapping = {}
    for task in client.specs.tasks.list(bench_id, split="train",
                                        run_id=[run_id], limit=200):
        if task.task_id in mapping or task.label is None or task.split != "train":
            raise ValueError("Duplicate or malformed source task")
        index = int(task.label.rsplit("-", 1)[1])
        if f"--task-id {index} --split train" not in (task.run_command or ""):
            raise ValueError(f"Cloud task index mismatch: {task.label}")
        mapping[task.task_id] = index
    return mapping


def _prompt_audit(client: Client, trajectory_id: str, task: dict) -> dict:
    detail = client.trajectories.retrieve(trajectory_id, include_steps=True,
                                          include_reward_components=True)
    if len(detail.steps or []) != 1:
        raise ValueError("SFT source trajectory must be a single decision")
    messages = detail.steps[0].messages
    if [message.role for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Unexpected source message roles")
    historical = messages[1].content
    current = render_prompt(task)
    changes = list(unified_diff(historical.splitlines(), current.splitlines(),
                                fromfile="historical", tofile="current",
                                lineterm=""))
    return {
        "trajectory_id": trajectory_id,
        "system_prompt_exact_match": messages[0].content == SYSTEM_PROMPT,
        "user_prompt_exact_match": historical == current,
        "user_prompt_diff": changes,
        "assistant_reply": messages[2].content,
        "native_reward_components": [component.model_dump(exclude_none=True)
                                     for component in detail.reward_components or []],
    }


def _guarded_replay_sample(client: Client, eligible: list, mapping: dict[str, int],
                           rows: dict) -> dict:
    """Regrade a frozen 120-shot source sample under today's playable guard.

    The sample is deterministic by trajectory ID; no model outcomes are used to
    select among already eligible source examples. It audits action diversity
    and old unguarded physics drift without changing cloud resources.
    """
    sample = sorted(eligible, key=lambda item: hashlib.sha256(
        f"sft-v4-replay-v1:{item.trajectory_id}".encode()).hexdigest()
    )[:GUARDED_REPLAY_SAMPLE]
    if len(sample) != GUARDED_REPLAY_SAMPLE:
        raise ValueError("Insufficient successful v4 shots to sample")
    diversity = Counter()
    intents = Counter()
    called_balls = Counter()
    called_pockets = Counter()
    errors = Counter()
    angles = []
    powers = []
    replay_rewards = []
    clean = 0
    same_native_reward = 0
    examples = []
    for position, item in enumerate(sample):
        task = rows["train"][mapping[item.task_id]]
        detail = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                              include_reward_components=True)
        if len(detail.steps or []) != 1 or not detail.steps[0].messages:
            raise ValueError("Source SFT trajectory lacks its full model exchange")
        reply = detail.steps[0].messages[-1].content
        shot = parse_shot(reply, task)
        action = shot.action
        intents[shot.intent] += 1
        angles.append(action.angle_deg)
        powers.append(action.power)
        if action.side_spin != 0:
            diversity["nonzero_side_spin"] += 1
        if action.top_spin != 0:
            diversity["nonzero_top_spin"] += 1
        if action.elevation_deg != 0:
            diversity["nonzero_elevation"] += 1
        if action.cue_x is not None:
            diversity["cue_placement"] += 1
        if action.call_ball is not None:
            called_balls[action.call_ball] += 1
        if action.call_pocket is not None:
            called_pockets[action.call_pocket] += 1
        try:
            system = guarded_simulate(task, action)
            _, physics = guarded_score(task, action, system)
            reward, info = grade_v3_shot(task, shot, system, physics)
            replay_rewards.append(reward)
            valid = reward >= THRESHOLD and not info["foul"] and \
                info["reward_kind"] in {"called_pot", "win"}
            clean += bool(valid)
            same_native_reward += reward == item.reward
            result = {"replayed_reward": reward, "clean_success": valid,
                      "reward_kind": info["reward_kind"],
                      "foul": info["foul"],
                      "ignored_separating_cushion_events":
                          info.get("ignored_separating_cushion_events", 0)}
        except Exception as exc:
            errors[type(exc).__name__] += 1
            result = {"replay_error": f"{type(exc).__name__}: {exc}"}
        examples.append({"trajectory_id": item.trajectory_id,
                         "task_index": task["id"],
                         "source_reward": item.reward, **result})
        if (position + 1) % 30 == 0:
            print(f"guarded replay {position + 1}/{len(sample)}", flush=True)
    return {
        "selection": "SHA256('sft-v4-replay-v1:' + trajectory_id), first 120",
        "sample_size": len(sample),
        "guarded_clean_success_count": clean,
        "guarded_clean_success_fraction": clean / len(sample),
        "exact_native_reward_match_count": same_native_reward,
        "replay_error_counts": dict(errors),
        "intent_counts": dict(intents),
        "action_nonzero_counts": dict(diversity),
        "action_nonzero_fractions": {key: diversity[key] / len(sample) for key in (
            "nonzero_side_spin", "nonzero_top_spin", "nonzero_elevation", "cue_placement")},
        "angle_deg_sample_range": [min(angles), max(angles)],
        "power_sample_range": [min(powers), max(powers)],
        "distinct_called_balls": sorted(called_balls, key=int),
        "called_ball_counts": dict(sorted(called_balls.items(), key=lambda pair: int(pair[0]))),
        "distinct_called_pockets": sorted(called_pockets),
        "called_pocket_counts": dict(sorted(called_pockets.items())),
        "replay_reward_min_max": [min(replay_rewards), max(replay_rewards)]
                                 if replay_rewards else None,
        "examples": examples,
    }


def _v9_action_sample(client: Client, eligible: list, mapping: dict[str, int],
                      rows: dict) -> dict:
    """Inspect the same-sized deterministic sample of guarded v9 successes."""
    sample = sorted(eligible, key=lambda item: hashlib.sha256(
        f"sft-v9-actions-v1:{item.trajectory_id}".encode()).hexdigest()
    )[:GUARDED_REPLAY_SAMPLE]
    if len(sample) != GUARDED_REPLAY_SAMPLE:
        raise ValueError("Insufficient successful v9 shots to sample")
    intents = Counter()
    nonzero = Counter()
    balls = Counter()
    pockets = Counter()
    angles = []
    powers = []
    reward_kinds = Counter()
    for position, item in enumerate(sample):
        task = rows["train"][mapping[item.task_id]]
        detail = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                              include_reward_components=True)
        if len(detail.steps or []) != 1 or not detail.steps[0].messages or \
                len(detail.reward_components or []) != 1:
            raise ValueError("v9 source trajectory lacks its native model exchange or grade")
        shot = parse_shot(detail.steps[0].messages[-1].content, task)
        info = json.loads(detail.reward_components[0].explanation)
        if not info.get("schema_valid") or info.get("foul") or \
                info.get("reward_kind") not in {"called_pot", "win"}:
            raise ValueError("v9 threshold admits a fouled or invalid example")
        reward_kinds[info["reward_kind"]] += 1
        action = shot.action
        intents[shot.intent] += 1
        angles.append(action.angle_deg)
        powers.append(action.power)
        nonzero["side_spin"] += action.side_spin != 0
        nonzero["top_spin"] += action.top_spin != 0
        nonzero["elevation"] += action.elevation_deg != 0
        nonzero["cue_placement"] += action.cue_x is not None
        if action.call_ball is not None:
            balls[action.call_ball] += 1
        if action.call_pocket is not None:
            pockets[action.call_pocket] += 1
        if (position + 1) % 30 == 0:
            print(f"v9 action sample {position + 1}/{len(sample)}", flush=True)
    return {
        "selection": "SHA256('sft-v9-actions-v1:' + trajectory_id), first 120",
        "sample_size": len(sample),
        "intent_counts": dict(intents),
        "reward_kind_counts": dict(reward_kinds),
        "action_nonzero_counts": dict(nonzero),
        "action_nonzero_fractions": {key: value / len(sample)
                                     for key, value in nonzero.items()},
        "angle_deg_sample_range": [min(angles), max(angles)],
        "power_sample_range": [min(powers), max(powers)],
        "distinct_called_balls": sorted(balls, key=int),
        "distinct_called_pockets": sorted(pockets),
    }


def _source(client: Client, label: str, config: dict, rows: dict) -> tuple[dict, set[str], set[str]]:
    run = client.rl.runs.retrieve(config["run_id"])
    if run.bench_id != config["bench_id"] or run.status not in {"succeeded", "cancelled"}:
        raise ValueError(f"Unexpected {label} training run identity/status")
    mapping = _task_index_map(client, bench_id=config["bench_id"],
                              run_id=config["run_id"])
    attempts = list(client.trajectories.list(training_run_id=config["run_id"],
                                             limit=200))
    if not attempts or any(attempt.task_id not in mapping for attempt in attempts):
        raise ValueError(f"Missing {label} task mapping")
    endings = Counter(attempt.termination_reason for attempt in attempts)
    completed = [attempt for attempt in attempts
                 if attempt.termination_reason == "ENV_DONE"
                 and attempt.reward is not None]
    selected = [attempt for attempt in completed if attempt.reward >= THRESHOLD]
    best_per_task_count = len({attempt.task_id for attempt in completed})
    ids = {mapping[attempt.task_id] for attempt in selected}
    selected_states = [rows["train"][index] for index in sorted(ids)]
    if any(state["split"] != "train" or state["id"] not in ids
           for state in selected_states):
        raise ValueError(f"{label} source selection escaped train split")
    phase_examples = Counter(rows["train"][mapping[attempt.task_id]]["phase"]
                             for attempt in selected)
    phase_states = Counter(state["phase"] for state in selected_states)
    category_examples = Counter(
        (rows["train"][mapping[attempt.task_id]]["phase"],
         rows["train"][mapping[attempt.task_id]]["placement"],
         rows["train"][mapping[attempt.task_id]]["group"])
        for attempt in selected
    )
    category_states = Counter((state["phase"], state["placement"], state["group"])
                              for state in selected_states)
    # Pick one full native trace in each major reward bucket. This verifies the
    # message provenance and scorer explanation without thousands of API calls.
    samples = {}
    for bucket in ("called_pot", "multi_pot", "win"):
        if label == "v4":
            choices = [attempt for attempt in selected if
                       (bucket == "called_pot" and attempt.reward == 0.78) or
                       (bucket == "multi_pot" and attempt.reward == 0.82) or
                       (bucket == "win" and attempt.reward == 1.0)]
        else:
            choices = [attempt for attempt in selected if
                       (bucket == "called_pot" and 0.78 <= attempt.reward < 1.0) or
                       (bucket == "win" and attempt.reward == 1.0)]
            if bucket == "multi_pot":
                continue
        if choices:
            sample = min(choices, key=lambda item: item.trajectory_id)
            samples[bucket] = _prompt_audit(
                client, sample.trajectory_id, rows["train"][mapping[sample.task_id]])
            explanation = json.loads(samples[bucket]["native_reward_components"][0]["explanation"])
            if not explanation.get("schema_valid") or explanation.get("foul"):
                raise ValueError(f"Sample {label}/{bucket} is invalid or fouled")
            if explanation.get("reward_kind") not in {"called_pot", "win"}:
                raise ValueError(f"Sample {label}/{bucket} is not a clean pot or win")
    report = {
        "run_id": config["run_id"], "bench_id": config["bench_id"],
        "run_status": run.status,
        "native_attempts": len(attempts),
        "native_endings": dict(sorted(endings.items())),
        "graded_env_done": len(completed),
        "all_env_done_task_ids": best_per_task_count,
        "best_per_task_expected_members": best_per_task_count,
        "best_per_task_below_threshold_task_ids": best_per_task_count - len(ids),
        "reward_threshold": THRESHOLD,
        "threshold_eligible_members": len(selected),
        "threshold_distinct_task_ids": len(ids),
        "threshold_distinct_state_fingerprints": len({_fingerprint(s) for s in selected_states}),
        "threshold_distinct_physical_geometries": len({_geometry(s) for s in selected_states}),
        "threshold_reward_values": {str(key): value for key, value in sorted(Counter(
            attempt.reward for attempt in selected).items())} if label == "v4" else
            {"min": min(attempt.reward for attempt in selected),
             "max": max(attempt.reward for attempt in selected)},
        "threshold_phase_examples": dict(sorted(phase_examples.items())),
        "threshold_phase_states": dict(sorted(phase_states.items())),
        "threshold_category_examples": {"/".join(key): value for key, value in sorted(category_examples.items())},
        "threshold_category_states": {"/".join(key): value for key, value in sorted(category_states.items())},
        "samples": samples,
    }
    if label == "v4":
        report["guarded_replay_sample"] = _guarded_replay_sample(
            client, selected, mapping, rows)
    else:
        report["action_sample"] = _v9_action_sample(
            client, selected, mapping, rows)
    return report, {_geometry(state) for state in selected_states}, {_fingerprint(state) for state in selected_states}


def main() -> None:
    client = Client()
    rows = {label: _load_rows(config["tasks_file"])
            for label, config in SOURCES.items()}
    source_reports = {}
    selected_geometry = {}
    selected_fingerprints = {}
    for label, config in SOURCES.items():
        source_reports[label], selected_geometry[label], selected_fingerprints[label] = \
            _source(client, label, config, rows[label])
        print(label, source_reports[label]["threshold_eligible_members"],
              source_reports[label]["threshold_distinct_task_ids"], flush=True)
    v4_geo = selected_geometry["v4"]
    v9_geo = selected_geometry["v9"]
    v9_train_geo = {_geometry(row) for row in rows["v9"]["train"]}
    test_sets = {
        "v4_test": {_geometry(row) for row in rows["v4"]["test"]},
        "v9_test": {_geometry(row) for row in rows["v9"]["test"]},
    }
    league_openings = [json.loads(line) for line in
                       (ROOT / "league_v4" / "openings.jsonl").read_text().splitlines()]
    test_sets["league_v4_test_openings"] = {
        _geometry(row) for row in league_openings if row["split"] == "test"
    }
    heldout_run = client.evals.runs.retrieve(V9_HELDOUT_EVAL)
    heldout_meta = list(client.trajectories.list(eval_run_id=V9_HELDOUT_EVAL,
                                                 limit=200))
    heldout_graded = [item for item in heldout_meta
                      if item.termination_reason == "ENV_DONE"
                      and item.reward is not None]
    heldout_eval = {
        "eval_run_id": V9_HELDOUT_EVAL,
        "bench_id": heldout_run.bench_id,
        "status": heldout_run.status,
        "split": heldout_run.task_selection.split,
        "parent_checkpoint_id": heldout_run.parent_checkpoint_id,
        "reward_threshold": THRESHOLD,
        "selected_task_count": heldout_run.task_selection.selected_task_count,
        "native_attempts": len(heldout_meta),
        "native_endings": dict(Counter(item.termination_reason
                                       for item in heldout_meta)),
        "graded_env_done": len(heldout_graded),
        "distinct_graded_task_ids": len({item.task_id for item in heldout_graded}),
        "threshold_eligible_members": sum(item.reward >= THRESHOLD
                                          for item in heldout_graded),
        "threshold_distinct_task_ids": len({item.task_id for item in heldout_graded
                                            if item.reward >= THRESHOLD}),
    }
    if (heldout_eval["bench_id"] != SOURCES["v9"]["bench_id"] or
            heldout_eval["status"] != "completed" or
            heldout_eval["split"] != "test" or
            heldout_eval["parent_checkpoint_id"] !=
            "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0" or
            heldout_eval["selected_task_count"] != 1200 or
            heldout_eval["native_attempts"] != 1200 or
            heldout_eval["native_endings"] != {"ENV_DONE": 1200} or
            heldout_eval["graded_env_done"] != 1200 or
            heldout_eval["distinct_graded_task_ids"] != 1200):
        raise ValueError("Held-out eval is not a complete, disjoint v9 step-49 test")
    overlap = {
        "v4_v9_selected_geometry": len(v4_geo & v9_geo),
        "v4_selected_in_v9_any_train_geometry": len(v4_geo & v9_train_geo),
        "v4_v9_selected_full_state": len(selected_fingerprints["v4"] &
                                         selected_fingerprints["v9"]),
        "v4_selected_vs_holdout_geometry": {
            label: len(v4_geo & geometry) for label, geometry in test_sets.items()
        },
        "v9_selected_vs_holdout_geometry": {
            label: len(v9_geo & geometry) for label, geometry in test_sets.items()
        },
        "holdout_geometry_counts": {label: len(geometry)
                                    for label, geometry in test_sets.items()},
    }
    if any(overlap["v4_selected_vs_holdout_geometry"].values()):
        raise ValueError("v4 SFT source overlaps held-out physical geometry")
    report = {
        "version": "shot-sft-source-audit-v1",
        "source": "native Trajectory training metadata plus frozen local task datasets",
        "note": ("reward_threshold and best_per_task are mutually exclusive Trajectory "
                 "dataset filters. Eligibility is native ENV_DONE and reward >= 0.78; "
                 "the v4 scorer assigns this range only to legal called pots or wins. "
                 "Individual reward explanations are sampled, not exhaustive."),
        "sources": source_reports,
        "heldout_v9_step49_eval": heldout_eval,
        "physical_geometry_overlap": overlap,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "report": str(OUTPUT),
        "v4_eligible": source_reports["v4"]["threshold_eligible_members"],
        "v4_states": source_reports["v4"]["threshold_distinct_task_ids"],
        "v9_eligible": source_reports["v9"]["threshold_eligible_members"],
        "v9_states": source_reports["v9"]["threshold_distinct_task_ids"],
        "geometry_overlap": overlap,
    }, indent=2))


if __name__ == "__main__":
    main()
