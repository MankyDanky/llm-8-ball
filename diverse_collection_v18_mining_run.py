"""Run and audit the bounded v18 train-only on-policy mining screen.

`plan`, `select`, and `status` do not create cloud resources. Paid commands
require --paid, a fresh provider wallet quote, stable prior bill reconciliation,
and separate holds for both optional mining profiles and the decisive screen.
Neither this runner nor its spec launches RL training.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import (DockerfileBuild, get_operation, start_push,
                            start_task_diagnostic)
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.harness import FOLLOWUP_SHOT_CAP
from decision_v11_run import (MODEL, ORG, checked_client, posted_costs,
                              runtime_digest, source_checkpoint,
                              verified_checkpoint)
from diverse_collection_v3_pilot import PROJECT_ID, require
from diverse_collection_v3.reward import OUTCOME_WEIGHT, TACTICAL_WEIGHT
from diverse_collection_v5.reward import grade_response
from diverse_collection_v18_mining.harness import REWARD_NAME
from diverse_collection_v18_mining.packaging import stage_runtime
from diverse_collection_v18_mining.protocol import (MAX_OUTPUT_TOKENS,
                                                    PROFILES, shot_messages)
from diverse_collection_v18_mining.selection import (MANIFEST_PATH, V6_SCENARIOS,
                                                     manifest, pinned_state,
                                                     verify_manifest)
from diverse_collection_v18_mining.spec import build_spec
from physics_v3.schema import parse_shot

import hybrid_continuation_gate_v16_run as budget_v16
from trajectory_wallet_snapshot_v18 import checked_wallet as checked_protected_wallet


ROOT = Path(__file__).resolve().parent
CAP_PER_PROFILE = Decimal("2")
MAX_PROFILES = len(PROFILES)
MINING_HOLD = CAP_PER_PROFILE * MAX_PROFILES
DECISIVE_SIGNAL_HOLD = Decimal("5")
EXISTING_PROTECTED_FLOOR = budget_v16.RECONCILED_WALLET_FLOOR
MIN_PROTECTED_WITH_MINING = (EXISTING_PROTECTED_FLOOR + MINING_HOLD +
                             DECISIVE_SIGNAL_HOLD)
NATIVE_SHOTS_PER_PROFILE = 120 * 2
MAX_CONTINUATION_MISMATCH_FRACTION = .02
HISTORIC_DIAGNOSTIC_UNIT = Decimal("0.0009473119167")
THREEFOLD_SHOT_PROJECTION = HISTORIC_DIAGNOSTIC_UNIT * NATIVE_SHOTS_PER_PROFILE * 3
require(THREEFOLD_SHOT_PROJECTION < CAP_PER_PROFILE and
        MIN_PROTECTED_WITH_MINING == Decimal("517.3128"),
        "V18 mining cost or protected reserve changed")
EVAL_OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": MAX_OUTPUT_TOKENS,
    "max_output_tokens_per_trajectory": MAX_OUTPUT_TOKENS,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_num_tasks": 120,
    "val_trajectories_per_task": 2,
    "val_max_concurrent_trajectories": 32,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_path(profile: str) -> Path:
    require(profile in PROFILES, "Unknown profile")
    return ROOT / f".trajectory-v18-mining-{profile}-state.json"


def report_path(profile: str) -> Path:
    require(profile in PROFILES, "Unknown profile")
    return ROOT / f"diverse_v18_mining_{profile}_report.json"


def read_state(profile: str) -> dict:
    path = state_path(profile)
    return json.loads(path.read_text()) if path.is_file() else {}


def save_state(profile: str, value: dict) -> None:
    path = state_path(profile)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


@contextmanager
def locked_state(profile: str):
    path = state_path(profile).with_suffix(".json.lock")
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v18-mining-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def identity(profile: str) -> dict:
    require(profile in PROFILES, "Unknown exact-live parent profile")
    spec = build_spec(profile)
    require(len(spec.tasks) == 120 and all(task.split == "train" for task in spec.tasks),
            "V18 mining must use exactly 120 train-only tasks")
    return {"profile": profile,
            "spec_name": spec.name,
            "project_id": PROJECT_ID,
            "model": MODEL,
            "checkpoint_id": PROFILES[profile]["checkpoint_id"],
            "manifest_sha256": _sha(MANIFEST_PATH),
            "runtime_sha256": staged_digest(),
            "options": EVAL_OPTIONS}


def checked_state(profile: str) -> dict:
    expected = identity(profile)
    saved = read_state(profile)
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"V18 mining {profile} saved {key} differs from pinned source")
    return {**expected, **saved}


def request_key(profile: str, operation: str, extra: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{build_spec(profile).name}/{PROFILES[profile]['checkpoint_id']}/"
                     f"{_sha(MANIFEST_PATH)}/{operation}/{extra}"))


def checked_parent(client: Client, profile: str) -> None:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    if profile == "step49-league-v4-4096":
        source_checkpoint(client, PROJECT_ID)
    else:
        verified_checkpoint(
            client, project=PROJECT_ID,
            training_id="trn_b07b1d247325418f84588877df4d80e2",
            checkpoint_id=PROFILES[profile]["checkpoint_id"])


def posted_mining_bills(client: Client) -> dict[str, Decimal]:
    """Fail closed if either optional profile crosses its planning cap."""
    _total, by_resource = posted_costs(client)
    bills = {}
    for profile in PROFILES:
        saved = read_state(profile)
        ids = {saved.get("diagnostic_id"), saved.get("upload_operation_id"),
               saved.get("bench_id"), saved.get("eval_id")}
        ids.update(row.get("diagnostic_id") for row in
                   saved.get("failed_diagnostics", []))
        bills[profile] = sum((Decimal(str(by_resource.get(resource_id, 0)))
                              for resource_id in ids if resource_id), Decimal(0))
        require(bills[profile] <= CAP_PER_PROFILE,
                f"Posted {profile} mining bill exceeds its two-credit planning cap")
    require(sum(bills.values(), Decimal(0)) <= MINING_HOLD,
            "Combined mining bills exceed the four-credit protected hold")
    return bills


def budget_guard(client: Client, wallet: str | None, wallet_at: str | None) -> dict:
    require(wallet is not None and wallet_at is not None,
            "Paid command requires --wallet-credits and --wallet-at-utc")
    first_bill, pilot_bill = budget_v16.reconciled_pilot_bill(
        client, budget_v16.read_state())
    balance, wallet_mode, ledger_drift = checked_protected_wallet(
        client, wallet, wallet_at,
        first_gate_posted_bill=first_bill,
        pilot_training_posted_bill=pilot_bill,
        protected_floor=MIN_PROTECTED_WITH_MINING)
    posted = posted_mining_bills(client)
    return {"wallet_credits": str(balance), "wallet_at_utc": wallet_at,
            "wallet_mode": wallet_mode,
            "snapshot_posted_ledger_drift_credits": str(ledger_drift),
            "prior_protected_floor_credits": str(EXISTING_PROTECTED_FLOOR),
            "both_mining_profiles_hold_credits": str(MINING_HOLD),
            "decisive_signal_screen_hold_credits": str(DECISIVE_SIGNAL_HOLD),
            "floor_with_both_profiles_credits": str(MIN_PROTECTED_WITH_MINING),
            "per_profile_cap_credits": str(CAP_PER_PROFILE),
            "pilot_bill_credits": str(pilot_bill),
            "first_gate_bill_credits": str(first_bill),
            "historical_threefold_shot_projection_credits":
                str(THREEFOLD_SHOT_PROJECTION),
            "posted_mining_bills_credits":
                {key: str(value) for key, value in posted.items()},
            "provider_dollar_or_rollout_autostop": False}


def verify_spec(client: Client, profile: str, bench_id: str) -> tuple[dict[str, int], str]:
    expected = build_spec(profile)
    remote = client.specs.retrieve(bench_id)
    require(remote.agent_id == PROJECT_ID and remote.name == expected.name and
            remote.description == expected.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Uploaded v18 mining spec differs or is not ready")
    local = {(task.split, task.name): task for task in expected.tasks}
    mapping, seen, runtimes = {}, set(), set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        key = (item.split, item.label)
        task = local.get(key)
        require(task is not None and key not in seen and item.task_id and
                item.task_id not in mapping and item.runtime_id and
                item.build_status == "ready" and
                item.run_command == task.run_command and
                {tag.label for tag in item.task_categories or []} == set(task.tags),
                f"Uploaded v18 mining task differs: {item.label}")
        seen.add(key)
        runtimes.add(item.runtime_id)
        mapping[item.task_id] = int(task.name.split("-")[-1])
    require(seen == set(local) and len(mapping) == 120 and len(runtimes) == 1,
            "V18 mining spec has missing tasks or mixed runtimes")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and bool(runtime[0].content_hash),
            "Uploaded v18 mining runtime content hash missing")
    return mapping, runtime[0].content_hash


def replay_native(item, detail, profile: str, source_id: int) -> dict:
    state = pinned_state(source_id)
    require(item.status == "completed" and item.termination_reason == "ENV_DONE" and
            item.reward is not None and detail.trajectory_id == item.trajectory_id and
            len(detail.steps or []) == 1 and not detail.steps[0].has_error,
            "Mining trajectory lacks one native ENV_DONE actor shot")
    messages = detail.steps[0].messages or []
    expected_messages = shot_messages(state, profile)
    require(len(messages) == 3 and
            [message.role for message in messages] ==
            ["system", "user", "assistant"] and
            messages[0].content == expected_messages[0]["content"] and
            messages[1].content == expected_messages[1]["content"] and
            isinstance(messages[2].content, str),
            "Native mining prompt differs from fixed exact-live prompt")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing native v18 mining reward component")
    grade = grade_response(messages[2].content, state)
    expected_explanation = json.loads(json.dumps({
        "source": "v6", "source_task_id": source_id,
        "split": "train", "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "profile": profile, **grade.summary()}))
    actual_explanation = json.loads(components[0].explanation)
    continuation_keys = {"reward", "continuation_outcome", "winner",
                         "followup_shots"}
    differing = [key for key in set(actual_explanation) | set(expected_explanation)
                 if key not in continuation_keys and
                 actual_explanation.get(key) != expected_explanation.get(key)]
    if (set(actual_explanation) != set(expected_explanation) or differing):
        raise RuntimeError(
            f"Native first-shot or tactical grade differs from physical replay: "
            f"trajectory={item.trajectory_id} source={source_id} "
            f"explanation_keys={sorted(differing)} "
            f"actual={actual_explanation} expected={expected_explanation}")
    native_reward = actual_explanation["reward"]
    if (type(native_reward) not in (int, float) or
            not math.isfinite(native_reward) or
            not math.isclose(float(item.reward), native_reward, rel_tol=0,
                             abs_tol=1e-6) or
            not math.isclose(float(components[0].value), native_reward,
                             rel_tol=0, abs_tol=1e-6)):
        raise RuntimeError("Native mining reward value differs from its explanation")
    if actual_explanation["kind"] == "continued_game":
        native_winner = actual_explanation["winner"]
        native_outcome = actual_explanation["continuation_outcome"]
        native_followup = actual_explanation["followup_shots"]
        expected_outcome = float(native_winner == state["turn"])
        formula = round(OUTCOME_WEIGHT * expected_outcome +
                        TACTICAL_WEIGHT * actual_explanation["tactical_reward"], 6)
        if (native_winner not in (0, 1) or
                native_outcome != expected_outcome or
                type(native_followup) is not int or
                not 1 <= native_followup <= FOLLOWUP_SHOT_CAP or
                not 0 <= actual_explanation["tactical_reward"] <= 1 or
                native_reward != formula or
                actual_explanation["first_event"]["foul"] or
                actual_explanation["first_event"]["winner_after"] is not None):
            raise RuntimeError("Native mining continuation reward arithmetic is invalid")
    elif actual_explanation != expected_explanation:
        raise RuntimeError("Native non-continuation reward differs from physical replay")
    mismatch_fields = sorted(key for key in continuation_keys
                             if actual_explanation[key] != expected_explanation[key])
    action = (parse_shot(messages[2].content, state).payload
              if grade.schema_valid else None)
    return {"trajectory_id": item.trajectory_id,
            "source_task_id": source_id,
            "scenario": state["scenario"],
            "rack_seed": state["rack_seed"],
            "state_sha256": state["state_sha256"],
            "profile": profile,
            "schema_valid": grade.schema_valid,
            "first_shot_foul": grade.kind == "first_shot_foul",
            "action": action,
            "reward": native_reward,
            "winner": actual_explanation["winner"],
            "followup_shots": actual_explanation["followup_shots"],
            "tactical_kind": actual_explanation["tactical_kind"],
            "tactical_metrics": actual_explanation["tactical_metrics"],
            "first_shot_tactical_verified": True,
            "native_reward_arithmetic_verified": True,
            "continuation_diverged": bool(mismatch_fields),
            "continuation_mismatch_fields": mismatch_fields,
            "local_reward": grade.reward,
            "local_winner": grade.winner,
            "local_followup_shots": grade.followup_shots}


def nominate(rows: list[dict], profile: str) -> dict:
    """Predeclared two-draw ranking; a later eight-draw screen decides signal."""
    candidates = manifest()["candidate_ids_by_scenario"]
    by_id: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_id[row["source_task_id"]].append(row)
    require(len(rows) == NATIVE_SHOTS_PER_PROFILE and
            len({row["trajectory_id"] for row in rows}) == len(rows) and
            set(by_id) == {item for ids in candidates.values() for item in ids} and
            all(len(group) == 2 for group in by_id.values()),
            "Mining report needs 240 unique native trajectories, two per table")
    mismatches = [row for row in rows if row.get("continuation_diverged")]
    require(all(row.get("first_shot_tactical_verified") is True and
                row.get("native_reward_arithmetic_verified") is True for row in rows)
            and len(mismatches) / len(rows) <= MAX_CONTINUATION_MISMATCH_FRACTION,
            "Mining nomination blocked by physical audit or continuation mismatch gate")
    per_table = []
    for scenario in V6_SCENARIOS:
        for rank, source_id in enumerate(candidates[scenario]):
            group = by_id[source_id]
            state = pinned_state(source_id)
            require(all(row["scenario"] == scenario and
                        row["state_sha256"] == state["state_sha256"] and
                        row["rack_seed"] == state["rack_seed"] and
                        row["profile"] == profile for row in group),
                    "Mining group identity changed")
            clean = [row for row in group if row["schema_valid"] and
                     not row["first_shot_foul"]]
            valid = [row for row in group if row["schema_valid"]]
            distinct = len({json.dumps(row["action"], sort_keys=True)
                            for row in clean})
            spread = (abs(clean[0]["reward"] - clean[1]["reward"])
                      if len(clean) == 2 else 0.0)
            winner_varies = (len(clean) == 2 and clean[0]["winner"] is not None
                             and clean[1]["winner"] is not None and
                             clean[0]["winner"] != clean[1]["winner"])
            material = len(clean) == 2 and distinct == 2 and spread >= .02
            # Material clean winner differences outrank reward-only signal;
            # the candidate order (already farthest-point diverse) breaks ties.
            tier = (4 if material and winner_varies else
                    3 if material else 2 if len(clean) == 2 and distinct == 2
                    else 1 if clean else 0)
            per_table.append({"scenario": scenario, "source_task_id": source_id,
                              "candidate_rank": rank, "rack_seed": state["rack_seed"],
                              "schema_valid": len(valid), "clean_shots": len(clean),
                              "distinct_clean_actions": distinct,
                              "clean_reward_spread": round(spread, 6),
                              "material_clean_reward_variation": bool(material),
                              "clean_winner_variation": bool(winner_varies),
                              "nomination_tier": tier})
    selected = {}
    for scenario in V6_SCENARIOS:
        entries = [row for row in per_table if row["scenario"] == scenario]
        best = sorted(entries, key=lambda row: (
            -row["nomination_tier"], -row["clean_reward_spread"],
            row["candidate_rank"]))[:5]
        selected[scenario] = [row["source_task_id"] for row in best]
    chosen = [row for row in per_table
              if row["source_task_id"] in selected[row["scenario"]]]
    require(len(chosen) == 75 and len({row["rack_seed"] for row in chosen}) == 75,
            "Nominated hard tables lost rack diversity")
    return {"candidate_ids_by_scenario": candidates,
            "selected_ids_by_scenario": selected,
            "selection_rule": "tier winner+material, material, distinct-clean, any-clean, else; then spread and geometry rank",
            "two_draws_are_exploratory_only": True,
            "total_native_rollouts": len(rows),
            "schema_valid_rollouts": sum(row["schema_valid"] for row in rows),
            "first_shot_fouls": sum(row["first_shot_foul"] for row in rows),
            "continuation_mismatch_count": len(mismatches),
            "continuation_mismatch_fraction": round(len(mismatches) / len(rows), 6),
            "continuation_mismatch_limit_fraction":
                MAX_CONTINUATION_MISMATCH_FRACTION,
            "continuation_mismatch_trajectory_ids": sorted(
                row["trajectory_id"] for row in mismatches),
            "tables_with_material_clean_reward_variation": sum(
                row["material_clean_reward_variation"] for row in per_table),
            "tables_with_clean_winner_variation": sum(
                row["clean_winner_variation"] for row in per_table),
            "per_table": per_table}


def diagnostic_report(client: Client, profile: str, diagnostic_id: str) -> dict:
    status = client.diagnostics.get_status(diagnostic_id)
    require(status.status == "completed", "Mining diagnostic is not complete")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    require(report.benchmark_diagnostic_id == diagnostic_id and
            report.status == "completed" and not report.failure and
            report.base_model_slug == MODEL and len(report.tasks or []) == 1,
            "Mining diagnostic did not complete exactly one model task")
    item = report.tasks[0]
    detail = client.trajectories.retrieve(
        item.trajectory_id, include_steps=True,
        include_reward_components=True)
    return replay_native(item, detail, profile,
                         manifest()["tables"][0]["source_task_id"])


def sample_report(client: Client, profile: str, bench_id: str, eval_id: str) -> dict:
    mapping, cloud_hash = verify_spec(client, profile, bench_id)
    run = client.evals.runs.retrieve(eval_id)
    choice = run.task_selection
    require(run.status == "completed" and run.agent_id == PROJECT_ID and
            run.bench_id == bench_id and run.base_model_slug == MODEL and
            run.parent_checkpoint_id == PROFILES[profile]["checkpoint_id"] and
            run.total_rollouts == NATIVE_SHOTS_PER_PROFILE and
            choice is not None and choice.split == "all" and
            choice.selected_task_count == 120 and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in EVAL_OPTIONS.items()),
            "Mining evaluation differs from pinned 120x2 train-only request")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    require(progress.total_rollouts == NATIVE_SHOTS_PER_PROFILE and
            progress.terminal_rollouts == NATIVE_SHOTS_PER_PROFILE and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == NATIVE_SHOTS_PER_PROFILE and
            all(getattr(live, key, None) == 0 for key in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts")),
            "Mining evaluation has missing or failed native attempts")
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id, limit=100))
    items = list(client.trajectories.list(eval_run_id=eval_id, limit=100))
    reward_by_id = {item.trajectory_id: item for item in rewards}
    require(len(rewards) == len(items) == NATIVE_SHOTS_PER_PROFILE and
            len(reward_by_id) == len(items) and
            {item.trajectory_id for item in items} == set(reward_by_id) and
            Counter(item.task_id for item in items) ==
            {task_id: 2 for task_id in mapping},
            "Mining evaluation lacks two native draws for every train task")

    def audit(item) -> dict:
        detail = client.trajectories.retrieve(
            item.trajectory_id, include_steps=True,
            include_reward_components=True)
        row = replay_native(item, detail, profile, mapping[item.task_id])
        native = reward_by_id[item.trajectory_id]
        require(native.task_id == item.task_id and
                math.isclose(float(native.reward), row["reward"], abs_tol=1e-6),
                "Mining native reward record differs from physical replay")
        return row

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(audit, items))
    require(run.reward_mean is not None and math.isclose(
        float(run.reward_mean), math.fsum(row["reward"] for row in rows) / len(rows),
        abs_tol=1e-5), "Mining mean differs from physical replay")
    return {"version": "diverse-v18-native-mining-report-v1",
            "profile": profile, "checkpoint_id": PROFILES[profile]["checkpoint_id"],
            "bench_id": bench_id, "eval_id": eval_id,
            "manifest_sha256": _sha(MANIFEST_PATH),
            "runtime_sha256": staged_digest(),
            "cloud_runtime_content_hash": cloud_hash,
            "summary": nominate(rows, profile),
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def _write_report(path: Path, report: dict) -> str:
    raw = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, path)
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "select", "status",
                                            "retire-failed-diagnostic",
                                            "diagnose", "diagnostic-report",
                                            "upload", "submit", "report"))
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--failed-diagnostic-id")
    parser.add_argument("--wallet-credits")
    parser.add_argument("--wallet-at-utc")
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    profile = args.profile
    verify_manifest()
    if args.command == "plan":
        print(json.dumps({"identity": identity(profile),
                          "candidate_ids_by_scenario":
                              manifest()["candidate_ids_by_scenario"],
                          "tasks": 120, "samples_per_identical_prompt": 2,
                          "native_shots": NATIVE_SHOTS_PER_PROFILE,
                          "per_profile_planning_cap_credits":
                              str(CAP_PER_PROFILE),
                          "both_profile_planning_hold_credits": str(MINING_HOLD),
                          "decisive_signal_screen_hold_credits":
                              str(DECISIVE_SIGNAL_HOLD),
                          "floor_with_both_profiles_credits":
                              str(MIN_PROTECTED_WITH_MINING),
                          "historical_threefold_shot_projection_credits":
                              str(THREEFOLD_SHOT_PROJECTION),
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "retire-failed-diagnostic":
        require(args.failed_diagnostic_id ==
                "bmd_dca64b5792cc48ea91efd5b0f3ae9580" and
                profile == "pilot-v14-4096",
                "Only the observed failed pilot diagnostic may be retired")
        expected = identity(profile)
        client = checked_client()
        with locked_state(profile):
            saved = read_state(profile)
            prior = saved.get("failed_diagnostics", [])
            if not saved.get("diagnostic_id") and any(
                    row.get("diagnostic_id") == args.failed_diagnostic_id
                    for row in prior):
                checked_state(profile)
                print(json.dumps({"retired_diagnostic_id": args.failed_diagnostic_id,
                                  "existing": True,
                                  "runtime_sha256": expected["runtime_sha256"]},
                                 indent=2))
                return
            for key, value in expected.items():
                if key != "runtime_sha256":
                    require(saved.get(key) == value,
                            f"Failed diagnostic state has changed {key}")
            require(saved.get("diagnostic_id") == args.failed_diagnostic_id and
                    saved.get("runtime_sha256") ==
                    "1dc72e7f904a7c4a71ad07ebfa40e6804c30e31d47f2716fb88cf17a8722ad32" and
                    not saved.get("bench_id") and not saved.get("eval_id"),
                    "Failed diagnostic receipt is not isolated to the old runtime")
            report = client.diagnostics.get_diagnostics(args.failed_diagnostic_id)
            require(report.status == "failed" and len(report.tasks or []) == 1 and
                    report.tasks[0].status == "failed" and
                    report.tasks[0].termination_reason == "ERROR" and
                    "AttributeError" in str(report.tasks[0].failure) and
                    "bot_user_prompt" in str(report.tasks[0].failure),
                    "Provider does not confirm the observed old-runtime failure")
            saved.setdefault("failed_diagnostics", []).append({
                "diagnostic_id": args.failed_diagnostic_id,
                "status": "failed", "termination_reason": "ERROR",
                "cause": "AttributeError: staged Game lacked bot_user_prompt",
                "runtime_sha256": saved["runtime_sha256"]})
            saved.pop("diagnostic_id")
            saved.pop("diagnostic_submitted", None)
            saved["runtime_sha256"] = expected["runtime_sha256"]
            save_state(profile, saved)
        print(json.dumps({"retired_diagnostic_id": args.failed_diagnostic_id,
                          "new_runtime_sha256": expected["runtime_sha256"],
                          "native_staged_smoke_tested": True,
                          "ready_for_new_diagnostic": True,
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "select":
        with locked_state(profile):
            saved = checked_state(profile)
            save_state(profile, saved)
        print(json.dumps({"selected_profile": profile,
                          "checkpoint_id": saved["checkpoint_id"],
                          "manifest_sha256": saved["manifest_sha256"],
                          "runtime_sha256": saved["runtime_sha256"],
                          "no_cloud_resource_created": True}, indent=2))
        return
    if args.command == "status":
        saved = checked_state(profile)
        result = {"profile": profile,
                  "diagnostic_id": saved.get("diagnostic_id"),
                  "bench_id": saved.get("bench_id"),
                  "eval_id": saved.get("eval_id"),
                  "report_sha256": saved.get("report_sha256")}
        if saved.get("eval_id"):
            client = checked_client()
            progress = client.evals.runs.progress(saved["eval_id"])
            result["evaluation_progress"] = {
                "total": progress.total_rollouts,
                "terminal": progress.terminal_rollouts,
                "remaining": progress.remaining_rollouts}
        print(json.dumps(result, indent=2))
        return
    saved = checked_state(profile)
    client = checked_client()
    checked_parent(client, profile)
    links = PlatformLinks(ORG)
    if args.command == "diagnostic-report":
        require(saved.get("diagnostic_id"), "Submit one mining diagnostic first")
        print(json.dumps(diagnostic_report(client, profile, saved["diagnostic_id"]),
                         indent=2))
        return
    if args.command == "report":
        require(saved.get("bench_id") and saved.get("eval_id"),
                "Submit mining evaluation first")
        report = sample_report(client, profile, saved["bench_id"], saved["eval_id"])
        with locked_state(profile):
            saved = checked_state(profile)
            sha = _write_report(report_path(profile), report)
            saved["report_sha256"] = sha
            save_state(profile, saved)
        print(json.dumps({"report": str(report_path(profile)),
                          "report_sha256": sha,
                          "eval_url": links.evaluation(saved["eval_id"]),
                          "selected_ids_by_scenario":
                              report["summary"]["selected_ids_by_scenario"]},
                         indent=2))
        return
    require(args.command in {"diagnose", "upload", "submit"}, "Unknown command")
    require(args.paid, "Cloud-writing commands require explicit --paid")
    with locked_state(profile):
        saved = checked_state(profile)
        budget = budget_guard(client, args.wallet_credits, args.wallet_at_utc)
        if args.command == "diagnose":
            if not saved.get("diagnostic_id"):
                require(not saved.get("diagnostic_submitted"),
                        "Ambiguous diagnostic receipt; inspect before retry")
                saved["diagnostic_submitted"] = True
                save_state(profile, saved)
                with tempfile.TemporaryDirectory(prefix="pool-v18-mining-diagnostic-") as folder:
                    root = stage_runtime(folder)
                    require(runtime_digest(root) == saved["runtime_sha256"],
                            "Mining runtime changed before diagnostic")
                    task = build_spec(profile).tasks[0].model_copy(
                        update={"runtime": DockerfileBuild("Dockerfile")})
                    receipt = start_task_diagnostic(
                        client, task, agent_id=PROJECT_ID, root=root,
                        base_model_slug=MODEL,
                        options={key: value for key, value in EVAL_OPTIONS.items()
                                 if not key.startswith("val_")})
                saved["diagnostic_id"] = receipt.benchmark_diagnostic_id
                save_state(profile, saved)
            print(json.dumps({"diagnostic_id": saved["diagnostic_id"],
                              "budget": budget}, indent=2))
            return
        require(saved.get("diagnostic_id"), "Native diagnostic required before upload")
        diagnostic_report(client, profile, saved["diagnostic_id"])
        if args.command == "upload":
            if not saved.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix="pool-v18-mining-upload-") as folder:
                    root = stage_runtime(folder)
                    require(runtime_digest(root) == saved["runtime_sha256"],
                            "Mining runtime changed before upload")
                    if saved.get("upload_operation_id"):
                        operation = get_operation(client, saved["upload_operation_id"])
                    else:
                        operation = start_push(
                            client, build_spec(profile), agent_id=PROJECT_ID,
                            root=root, build_images=True,
                            idempotency_key=request_key(profile, "upload", saved["runtime_sha256"]))
                        saved["upload_operation_id"] = operation.id
                        save_state(profile, saved)
                    result = operation.result(timeout=45 * 60)
                    saved["bench_id"] = result.status.bench_id
                    save_state(profile, saved)
            _, cloud_hash = verify_spec(client, profile, saved["bench_id"])
            require(saved.get("cloud_runtime_content_hash", cloud_hash) == cloud_hash,
                    "Uploaded mining runtime changed")
            saved["cloud_runtime_content_hash"] = cloud_hash
            save_state(profile, saved)
            print(json.dumps({"bench_id": saved["bench_id"],
                              "url": links.spec(PROJECT_ID, saved["bench_id"]),
                              "budget": budget}, indent=2))
            return
        require(saved.get("bench_id"), "Upload mining spec before evaluation")
        _, cloud_hash = verify_spec(client, profile, saved["bench_id"])
        require(saved.get("cloud_runtime_content_hash") == cloud_hash,
                "Cloud runtime hash changed before mining evaluation")
        if not saved.get("eval_id"):
            receipt = client.evals.create(
                bench_id=saved["bench_id"], base_model_slug=MODEL,
                parent_checkpoint_id=PROFILES[profile]["checkpoint_id"],
                task_split="all", options=EVAL_OPTIONS,
                display_name=f"V18 train-only fixed-prompt mining {profile} 120x2",
                idempotency_key=request_key(profile, "eval", saved["bench_id"]))
            saved["eval_id"] = receipt.eval_run_id
            save_state(profile, saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": links.evaluation(saved["eval_id"]),
                          "native_rollouts_planned": NATIVE_SHOTS_PER_PROFILE,
                          "budget": budget}, indent=2))


if __name__ == "__main__":
    main()
