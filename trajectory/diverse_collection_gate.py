"""Read-only native and dataset gates for a future diverse-shot collector.

This module never submits a spec, evaluation, training run, or dataset write.
The caller must name a completed run explicitly. Every scored response is
replayed through the guarded playable game before it can count as an SFT source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from trajectory import Client

from decision_v10.harness import game_from_state
from decision_v11_run import MODEL, ORG, SOURCE_CHECKPOINT_ID
from sft_promotion_budget import posted_costs
from diverse_collection_v1.dataset import count, geometry_hash, load_state
from diverse_collection_v1.reward import IMPORT_THRESHOLD, grade_response
from diverse_collection_v1.spec import SPEC_NAME, task_spec
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot


ROOT = Path(__file__).resolve().parent
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
REWARD_NAME = "diverse_v1_guarded_outcome"
SCENARIOS = ("break", "safety", "position")
DESIRED_KIND = {
    "break": "useful_legal_break",
    "safety": "effective_legal_defense",
    "position": "effective_spin_position",
}
PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
STARTING_CREDITS_USD = 1000.0  # User-reported; wallet balance is unavailable.
BASE_RESERVE_USD = 325.0
BATCH4_RUN_ID = "trn_b67337193e3a422386ecfb11995e4257"
BATCH4_ALLOWANCE_USD = 75.0
BATCH1_RUN_ID = "trn_12007545981f4e06986ac2aa41e1772f"
BATCH1_ALLOWANCE_USD = 20.0
PROMPT_GATE_STATE = ROOT / ".trajectory-prompt-gate-v12-state.json"
PROMPT_GATE_REPORT = ROOT / "prompt_gate_v12_report.json"
PROMPT_ALLOWANCE_USD = 60.0
DIAGNOSTIC_ALLOWANCE_USD = 10.0


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def task_index(label: str, split: str) -> int:
    prefix = f"diverse-v1-{split}-"
    require(label.startswith(prefix) and label[len(prefix):].isdigit(),
            f"Unexpected collector task: {label}")
    index = int(label[len(prefix):])
    require(task_spec(index, split).name == label,
            f"Unrecognized collector task: {label}")
    return index


def verify_spec(client: Client, bench_id: str) -> dict[str, tuple[str, int]]:
    spec = client.specs.retrieve(bench_id)
    require(spec.name == SPEC_NAME and spec.agent_id == PROJECT_ID,
            "Run uses the wrong project or collector spec")
    require(client.specs.retrieve_readiness(bench_id).ready,
            "Collector spec is not ready")
    mapping: dict[str, tuple[str, int]] = {}
    identities: set[tuple[str, int]] = set()
    runtimes: set[str] = set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        require(item.split in {"train", "test"} and item.label is not None,
                "Collector task has unexpected split or label")
        index = task_index(item.label, item.split)
        expected = task_spec(index, item.split)
        identity = (item.split, index)
        require(identity not in identities and item.task_id and
                item.task_id not in mapping and item.runtime_id and
                item.build_status == "ready" and
                item.run_command == expected.run_command and
                {category.label for category in item.task_categories or []} ==
                set(expected.tags),
                f"Cloud collector task differs from frozen local task: {identity}")
        identities.add(identity)
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    require(len(runtimes) == 1 and len(mapping) >= 6,
            "Collector spec has missing tasks or mixed runtimes")
    for split in ("train", "test"):
        ids = sorted(i for s, i in identities if s == split)
        require(ids == list(range(len(ids))) and len(ids) >= 3 and
                len(ids) % 3 == 0 and len(ids) <= count(split),
                f"Collector {split} tasks are not a balanced prefix")
    return mapping


def verify_run(client: Client, run_id: str, kind: str,
               bench_id: str, split: str) -> None:
    require(kind in {"training", "eval"}, "Run kind must be training or eval")
    require(split in {"train", "test"} and
            (kind != "training" or split == "train"),
            "Training collection must use train tasks")
    if kind == "training":
        run = client.rl.runs.retrieve(run_id)
        require(run.status in {"succeeded", "cancelled"},
                "Only terminal succeeded/cancelled training runs are importable")
    else:
        run = client.evals.runs.retrieve(run_id)
        require(run.status == "completed", "Heldout evaluation is not completed")
        require(run.task_selection is not None and
                run.task_selection.split == split,
                "Evaluation task split differs from requested source split")
    require(run.bench_id == bench_id and run.agent_id == PROJECT_ID and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == SOURCE_CHECKPOINT_ID,
            "Collector run is not the pinned step-49 Qwen/spec")


def replay_row(metadata, detail, identity: tuple[str, int]) -> dict:
    split, index = identity
    state = load_state(index, split)
    require(metadata.status == "completed" and
            metadata.termination_reason == "ENV_DONE" and
            metadata.reward is not None,
            "Only completed native ENV_DONE rows can be replayed")
    require(detail.trajectory_id == metadata.trajectory_id and
            detail.task_id == metadata.task_id and
            detail.reward == metadata.reward and
            len(detail.steps or []) == 1 and
            not detail.steps[0].has_error,
            "Native trajectory has unexpected identity or trainable steps")
    messages = detail.steps[0].messages or []
    require(len(messages) == 3 and
            [message.role for message in messages] ==
            ["system", "user", "assistant"] and
            messages[0].content == SYSTEM_PROMPT and
            messages[1].content == observation(game_from_state(state),
                                               state["shot_index"]) and
            isinstance(messages[2].content, str),
            "Captured actor prompt/reply differs from the playable protocol")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing native diverse-outcome reward component")
    native = json.loads(components[0].explanation)
    grade = grade_response(messages[2].content, state)
    replayed = json.loads(json.dumps({"task_id": index, "split": split,
                                      "scenario": state["scenario"],
                                      "state_sha256": state["state_sha256"],
                                      **grade.summary()}))
    require(native == replayed and
            math.isclose(grade.reward, float(metadata.reward), abs_tol=1e-6) and
            math.isclose(grade.reward, float(components[0].value), abs_tol=1e-6),
            "Native reward differs from independent guarded physical replay")
    parsed = (parse_shot(messages[2].content, state)
              if grade.schema_valid else None)
    action = parsed.payload if parsed else {}
    return {
        "trajectory_id": metadata.trajectory_id,
        "task_id": metadata.task_id,
        "split": split,
        "task_index": index,
        "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "geometry_sha256": geometry_hash(state),
        "reward": grade.reward,
        "kind": grade.kind,
        "intent": grade.intent,
        "schema_valid": grade.schema_valid,
        "desired_outcome": grade.kind == DESIRED_KIND[state["scenario"]],
        "import_eligible": grade.reward >= IMPORT_THRESHOLD,
        "angle_deg": action.get("angle_deg"),
        "power": action.get("power"),
        "side_spin": action.get("side_spin"),
        "top_spin": action.get("top_spin"),
        "elevation_deg": action.get("elevation_deg"),
        "cue_placement": (action.get("cue_x"), action.get("cue_y"))
                         if "cue_x" in action else None,
    }


def summarize(rows: list[dict], *, source_kind: str) -> dict:
    require(source_kind in {"training", "eval"}, "Bad source kind")
    require(len({row["trajectory_id"] for row in rows}) == len(rows),
            "Duplicate trajectory in source report")
    by_scenario = {}
    for scenario in SCENARIOS:
        cohort = [row for row in rows if row["scenario"] == scenario]
        desired = [row for row in cohort if row["desired_outcome"]]
        eligible = [row for row in cohort if row["import_eligible"]]
        distinct_states = len({row["state_sha256"] for row in cohort})
        rewards_by_state: dict[str, list[float]] = defaultdict(list)
        for row in cohort:
            rewards_by_state[row["state_sha256"]].append(row["reward"])
        varying_states = sum(max(values) - min(values) >= .02
                             for values in rewards_by_state.values())
        max_state_share = (max(Counter(row["state_sha256"] for row in eligible).values()) /
                           len(eligible)) if eligible else 0.0
        by_scenario[scenario] = {
            "native_env_done": len(cohort),
            "distinct_states": distinct_states,
            "desired_outcomes": len(desired),
            "desired_distinct_states": len({row["state_sha256"] for row in desired}),
            "desired_yield": round(len(desired) / len(cohort), 6) if cohort else 0.0,
            "within_state_material_reward_variation": varying_states,
            "import_eligible": len(eligible),
            "eligible_desired_fraction": round(len(desired) / len(eligible), 6)
                                        if eligible else 0.0,
            "eligible_largest_state_share": round(max_state_share, 6),
            "nonzero_side_spin": sum(row["side_spin"] not in (None, 0)
                                     for row in cohort),
            "nonzero_top_spin": sum(row["top_spin"] not in (None, 0)
                                    for row in cohort),
            "nonzero_elevation": sum(row["elevation_deg"] not in (None, 0)
                                     for row in cohort),
            "intents": dict(Counter(row["intent"] for row in cohort)),
            "kinds": dict(Counter(row["kind"] for row in cohort)),
        }
    # Collection remains a diagnostic until it produces distinct native
    # examples of both rare skills. Positive reward on a witness alone is not
    # accepted, and legal wins cannot stand in for actual spin/defense.
    signal = (
        source_kind == "training" and
        all(by_scenario[s]["native_env_done"] >= 8 for s in SCENARIOS) and
        by_scenario["break"]["desired_distinct_states"] >= 2 and
        by_scenario["safety"]["desired_outcomes"] >= 3 and
        by_scenario["safety"]["desired_distinct_states"] >= 2 and
        by_scenario["safety"]["within_state_material_reward_variation"] >= 2 and
        by_scenario["position"]["desired_outcomes"] >= 3 and
        by_scenario["position"]["desired_distinct_states"] >= 2 and
        by_scenario["position"]["within_state_material_reward_variation"] >= 2 and
        by_scenario["safety"]["eligible_desired_fraction"] >= .75 and
        by_scenario["position"]["eligible_desired_fraction"] >= .75
    )
    return {
        "native_env_done": len(rows),
        "schema_invalid": sum(not row["schema_valid"] for row in rows),
        "distinct_states": len({row["state_sha256"] for row in rows}),
        "scenarios": by_scenario,
        "passes_train_signal_screen": signal,
        "screen_rule": ("At least eight native samples per scenario, two distinct useful "
                        "break states, three effective safety and three effective "
                        "side-spin outcomes each across two states, at least two "
                        "within-state material reward variations in each rare-skill "
                        "scenario, and at least 75% desired skill among eligible "
                        "rare-skill imports."),
    }


def audit_source(client: Client, bench_id: str, run_id: str,
                 kind: str, split: str) -> dict:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    mapping = verify_spec(client, bench_id)
    verify_run(client, run_id, kind, bench_id, split)
    iterator = (client.trajectories.list(training_run_id=run_id, limit=100)
                if kind == "training" else
                client.trajectories.list(eval_run_id=run_id, limit=100))
    attempts = list(iterator)
    require(attempts and len({row.trajectory_id for row in attempts}) == len(attempts),
            "Source run has no unique native attempts")
    rows = []
    for item in attempts:
        require(item.task_id in mapping, "Source contains task outside frozen spec")
        require(mapping[item.task_id][0] == split,
                "Source run contains a task from the wrong split")
        if item.status != "completed" or item.termination_reason != "ENV_DONE":
            continue
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        rows.append(replay_row(item, detail, mapping[item.task_id]))
    summary = summarize(rows, source_kind=kind)
    healthy = (len(rows) / len(attempts) >= .95 and
               not any(item.termination_reason in {"ERROR", "TRUNCATION"}
                       for item in attempts))
    summary["source_attempt_quality_passes"] = healthy
    summary["passes_train_signal_screen"] = (
        summary["passes_train_signal_screen"] and healthy)
    result = {
        "version": "diverse-collector-native-source-v1",
        "bench_id": bench_id, "source_run_id": run_id,
        "source_kind": kind, "source_split": split, "model": MODEL,
        "parent_checkpoint_id": SOURCE_CHECKPOINT_ID,
        "prompt_sha256": PROMPT_SHA256,
        "attempts": len(attempts),
        "endings": dict(Counter(item.termination_reason for item in attempts)),
        "summary": summary,
        "rows": sorted(rows, key=lambda row: row["trajectory_id"]),
    }
    return result


def expected_members(reports: list[dict], threshold: float) -> dict[str, dict]:
    require(0 <= threshold <= 1, "Threshold must be within [0,1]")
    expected = {}
    for report in reports:
        require(report["version"] == "diverse-collector-native-source-v1" and
                report["prompt_sha256"] == PROMPT_SHA256 and
                report["parent_checkpoint_id"] == SOURCE_CHECKPOINT_ID,
                "Source report is not the audited collector")
        source_kind = report["source_kind"]
        require(source_kind in {"training", "eval"}, "Bad source report kind")
        for row in report["rows"]:
            require(row["split"] == ("train" if source_kind == "training" else "test"),
                    "Source report contains a task from the wrong split")
            if row["reward"] < threshold:
                continue
            tid = row["trajectory_id"]
            require(tid not in expected, "Source reports contain duplicate trajectory")
            expected[tid] = {
                "split": "train" if source_kind == "training" else "heldout",
                "source_type": "training_run" if source_kind == "training" else "eval_run",
                "source_id": report["source_run_id"],
                "reward": row["reward"],
                "scenario": row["scenario"],
                "kind": row["kind"],
                "state_sha256": row["state_sha256"],
            }
    return expected


def audit_members(client: Client, dataset_id: str,
                  reports: list[dict], threshold: float) -> dict:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    expected = expected_members(reports, threshold)
    dataset = client.datasets.retrieve(dataset_id)
    require(dataset.agent_id == PROJECT_ID and dataset.status in {"draft", "finalized"},
            "Wrong project or dataset status")
    members = list(client.datasets.members.list(dataset_id, limit=100))
    actual = {member.trajectory_id: member for member in members}
    require(len(actual) == len(members) and set(actual) == set(expected),
            "Dataset members differ from all threshold-eligible native rows")
    for tid, row in expected.items():
        member = actual[tid]
        require(member.split == row["split"] and
                member.source_type == row["source_type"] and
                member.source_id == row["source_id"] and
                math.isclose(member.reward, row["reward"], abs_tol=1e-6),
                f"Dataset member {tid} has wrong source, split, or reward")
    train = [row for row in expected.values() if row["split"] == "train"]
    heldout = [row for row in expected.values() if row["split"] == "heldout"]
    require(dataset.train_count == len(train) and
            dataset.heldout_count == len(heldout),
            "Dataset metadata counts differ from native members")
    require({row["state_sha256"] for row in train}.isdisjoint(
                {row["state_sha256"] for row in heldout}),
            "Train and heldout dataset states overlap")
    by_scenario = {scenario: {
        "train": sum(row["scenario"] == scenario for row in train),
        "heldout": sum(row["scenario"] == scenario for row in heldout),
        "desired_train": sum(row["scenario"] == scenario and
                             row["kind"] == DESIRED_KIND[scenario] for row in train),
    } for scenario in SCENARIOS}
    # Do not finalize a rare-action SFT source if ordinary wins or duplicate
    # easy breaks swamp the two intended skills. Separate scenario runs are
    # permitted because the importer only filters by run and reward.
    balanced = (
        all(by_scenario[s]["train"] > 0 and by_scenario[s]["heldout"] > 0
            for s in SCENARIOS) and
        min(by_scenario[s]["train"] for s in SCENARIOS) /
        max(by_scenario[s]["train"] for s in SCENARIOS) >= .5 and
        all(by_scenario[s]["desired_train"] /
            by_scenario[s]["train"] >= .75 for s in ("safety", "position"))
    )
    return {"dataset_id": dataset_id, "status": dataset.status,
            "threshold": threshold, "train_count": len(train),
            "heldout_count": len(heldout), "scenarios": by_scenario,
            "passes_balanced_rare_skill_membership": balanced,
            "supports_long_sft_now": False,
            "remaining_gate": ("Validate the tactical reward against paired "
                               "full-game continuation outcomes, then complete "
                               "a small SFT pilot and independent game gate."),
            "warning": ("Membership proves source quality and balance, not a "
                        "full-game improvement. A candidate still needs fresh paired games.")}


def plan() -> dict:
    from diverse_collection_v1.dataset import verify_exclusions
    from diverse_collection_v1.packaging import stage_runtime
    from tempfile import TemporaryDirectory

    verify_exclusions()
    with TemporaryDirectory(prefix="pool-diverse-gate-") as directory:
        runtime = stage_runtime(directory)
        require(not (runtime / "diverse_collection_v1" /
                     "selection_witnesses.json").exists(),
                "Private witness leaked into runtime")
    return {
        "spec": SPEC_NAME, "project_id": PROJECT_ID,
        "model": MODEL, "source_checkpoint_id": SOURCE_CHECKPOINT_ID,
        "train_tasks": count("train"), "test_tasks": count("test"),
        "scenarios": list(SCENARIOS), "prompt_sha256": PROMPT_SHA256,
        "model_controls": "unrestricted physics_v3.schema full-v3 JSON",
        "dataset_api": "add_trajectories: training-run train / eval-run heldout; reward_threshold only",
        "native_screen": summarize([], source_kind="training")["screen_rule"],
        "cloud_resource_created": False,
    }


def budget_arithmetic(posted_usd: float, batch4_posted: float,
                      batch1_posted: float, prompt_remaining: float,
                      diagnostic_allowance: float = DIAGNOSTIC_ALLOWANCE_USD) -> dict:
    values = (posted_usd, batch4_posted, batch1_posted, prompt_remaining,
              diagnostic_allowance)
    require(all(type(value) in {int, float} and math.isfinite(value) and value >= 0
                for value in values), "Budget inputs must be finite nonnegative USD")
    batch4_remaining = max(0.0, BATCH4_ALLOWANCE_USD - batch4_posted)
    batch1_remaining = max(0.0, BATCH1_ALLOWANCE_USD - batch1_posted)
    headroom = (STARTING_CREDITS_USD - posted_usd - batch4_remaining -
                batch1_remaining - prompt_remaining - BASE_RESERVE_USD -
                diagnostic_allowance)
    return {
        "posted_organization_usd": round(posted_usd, 4),
        "batch4_unposted_allowance_usd": round(batch4_remaining, 4),
        "batch1_unposted_allowance_usd": round(batch1_remaining, 4),
        "prompt_experiment_remaining_allowance_usd": round(prompt_remaining, 4),
        "standing_reserve_usd": BASE_RESERVE_USD,
        "prospective_diagnostic_allowance_usd": diagnostic_allowance,
        "arithmetic_headroom_after_diagnostic_usd": round(headroom, 4),
        "passes_arithmetic": headroom >= 0,
        "verified_wallet_balance": False,
        "provider_dollar_cap": False,
    }


def live_budget(client: Client) -> dict:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    posted, by_run = posted_costs(client)
    prompt_remaining = PROMPT_ALLOWANCE_USD
    prompt_status = None
    prompt_eval_id = None
    if PROMPT_GATE_STATE.exists():
        saved = json.loads(PROMPT_GATE_STATE.read_text())
        prompt_eval_id = saved.get("run_id")
        if prompt_eval_id:
            prompt_status = client.evals.runs.retrieve(prompt_eval_id).status
            # A terminal native report plus posted final run bill is the point
            # at which the whole-experiment commitment can be released. The
            # standing $75 unsettled reserve still protects diagnostics.
            if (prompt_status == "completed" and
                    by_run.get(prompt_eval_id, 0) > 0 and
                    PROMPT_GATE_REPORT.exists()):
                prompt_remaining = 0.0
    result = budget_arithmetic(
        posted, by_run.get(BATCH4_RUN_ID, 0.0),
        by_run.get(BATCH1_RUN_ID, 0.0), prompt_remaining)
    result.update({"prompt_eval_id": prompt_eval_id,
                   "prompt_status": prompt_status,
                   "prompt_final_bill_posted": bool(prompt_eval_id and
                                                     by_run.get(prompt_eval_id, 0) > 0),
                   "known_prompt_run_active": prompt_status not in
                   (None, "completed", "failed", "cancelled")})
    result["passes"] = (result["passes_arithmetic"] and
                        not result["known_prompt_run_active"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "budget", "audit-source",
                                             "audit-dataset"))
    parser.add_argument("--bench-id")
    parser.add_argument("--run-id")
    parser.add_argument("--kind", choices=("training", "eval"))
    parser.add_argument("--split", choices=("train", "test"))
    parser.add_argument("--dataset-id")
    parser.add_argument("--source-report", type=Path, action="append")
    parser.add_argument("--threshold", type=float, default=IMPORT_THRESHOLD)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return
    client = Client()
    if args.command == "budget":
        result = live_budget(client)
    elif args.command == "audit-source":
        if not args.bench_id or not args.run_id or not args.kind or not args.split:
            parser.error("audit-source needs --bench-id, --run-id, --kind, and --split")
        result = audit_source(client, args.bench_id, args.run_id,
                              args.kind, args.split)
    else:
        if not args.dataset_id or not args.source_report:
            parser.error("audit-dataset needs --dataset-id and --source-report")
        reports = [json.loads(path.read_text()) for path in args.source_report]
        result = audit_members(client, args.dataset_id, reports, args.threshold)
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.output}")
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(args.output.resolve())
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
