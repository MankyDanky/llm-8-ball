"""Finite 32-shot seeded-presentation screen; no training command exists here.

`plan` is offline. The cloud-write commands require a recent wallet quote and
an externally reconciled protected reserve; the two-credit ceiling is a
planning envelope, not a provider-enforced stop. Run `diagnose` first, audit
it, then `upload`, `submit`, and finally `report` after all 32 shots finish.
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
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import DockerfileBuild, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v10.harness import game_from_state
from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              checked_client, runtime_digest, source_checkpoint)
from diverse_collection_v3_pilot import PROJECT_ID, require
from diverse_collection_v5.reward import grade_response
from diverse_collection_v5_seeded.harness import REWARD_NAME
from diverse_collection_v5_seeded.packaging import stage_runtime
from diverse_collection_v5_seeded.prompt import (observation,
                                                 presentation_seed,
                                                 public_state_sha256)
from diverse_collection_v5_seeded.spec import PINNED, build_spec, pinned_state
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v5-seeded-mini-state.json"
REPORT = ROOT / "diverse_v5_seeded_mini_report.json"
SCREEN = build_spec()
TASKS = tuple(SCREEN.tasks)
SAMPLE_ROLLOUTS = 32
SCREEN_CAP = Decimal("2")
# These are the current separately protected commitments from the shared
# budget ledger. The first game gate holds its full 69-credit cap until its
# native report and two posted-bill snapshots are reconciled. After that,
# the fresh wallet is already net of its posted bill and keeps a one-credit
# late-charge tail. The 66-credit continuation gate and 31-credit external
# match hold are preserved in either case. The earlier 432-shot v5 screen's
# two-credit allowance remains protected until its own bill settles; this
# new mini-screen receives a separate two-credit planning cap.
NON_EVAL_HOLDS = Decimal("409.3128")
FIRST_GATE_UNSETTLED_CAP = Decimal("69")
FIRST_GATE_POSTED_TAIL = Decimal("1")
NEXT_GAME_GATE_CAP = Decimal("66")
EXTERNAL_MATCH_RESERVE = Decimal("31")
PRIOR_V5_SCREEN_UNSETTLED_HOLD = Decimal("2")
WALLET_ANCHOR = Decimal("542.04")
MIN_PROTECTED_UNSETTLED = (NON_EVAL_HOLDS + FIRST_GATE_UNSETTLED_CAP +
                           NEXT_GAME_GATE_CAP + EXTERNAL_MATCH_RESERVE +
                           PRIOR_V5_SCREEN_UNSETTLED_HOLD)
MIN_PROTECTED_RECONCILED = (NON_EVAL_HOLDS + FIRST_GATE_POSTED_TAIL +
                            NEXT_GAME_GATE_CAP + EXTERNAL_MATCH_RESERVE +
                            PRIOR_V5_SCREEN_UNSETTLED_HOLD)
require(MIN_PROTECTED_UNSETTLED == Decimal("577.3128") and
        MIN_PROTECTED_RECONCILED == Decimal("509.3128"),
        "Seeded mini-screen protected budget arithmetic changed")
EVAL_OPTIONS = {
    "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_num_tasks": 32,
    "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 8,
}
require(len(TASKS) == SAMPLE_ROLLOUTS, "Seeded mini-screen task count changed")


def task_identity(task) -> tuple[str, str, int, int]:
    parts = task.name.split("-")
    require(len(parts) == 6 and parts[0] == "seedv5" and
            parts[4] == "repeat", "Unexpected seeded task name")
    identity = (parts[1], parts[2], int(parts[3]), int(parts[5]))
    pinned_state(*identity[:3])
    require(0 <= identity[3] < 4, "Unexpected presentation repeat index")
    return identity


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-seeded-mini-plan-") as folder:
        return runtime_digest(stage_runtime(folder))


def identity() -> dict:
    require(all(1 <= len(tag) <= 64 for task in TASKS for tag in task.tags),
            "Seeded task tag exceeds 64 characters")
    return {"spec_name": SCREEN.name, "project_id": PROJECT_ID,
            "model": MODEL, "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "runtime_sha256": staged_digest()}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def write_state(saved: dict) -> None:
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def checked_state() -> dict:
    expected = identity()
    saved = read_state()
    for key, value in expected.items():
        require(saved.get(key, value) == value,
                f"Saved mini-screen state differs in {key}")
    return {**expected, **saved}


def request_key(operation: str, digest: str) -> str:
    return str(uuid5(NAMESPACE_URL,
                     f"{ORG}/{SCREEN.name}/{digest}/{SOURCE_CHECKPOINT_ID}/{operation}"))


def budget_guard(wallet: str | None, observed_at: str | None,
                 protected: str | None, *,
                 first_gate_posted_bill: Decimal | None = None) -> dict:
    require(all(value is not None for value in (wallet, observed_at, protected)),
            "Paid command requires --wallet-credits, --wallet-at-utc, and --protected-credits")
    try:
        current = Decimal(wallet)
        reserve = Decimal(protected)
        observed = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise ValueError("Invalid wallet or UTC quote") from exc
    now = datetime.now(timezone.utc)
    require(observed.tzinfo is not None and 0 <= (now - observed).total_seconds() <= 900,
            "Wallet quote must be within the past 15 minutes")
    minimum = (MIN_PROTECTED_RECONCILED if first_gate_posted_bill is not None
               else MIN_PROTECTED_UNSETTLED)
    require(current.is_finite() and reserve.is_finite() and reserve >= minimum and
            current - reserve >= SCREEN_CAP,
            "Fresh wallet does not cover code-enforced reserves plus two-credit screen cap")
    if first_gate_posted_bill is not None:
        require(first_gate_posted_bill > 0 and
                current <= WALLET_ANCHOR - first_gate_posted_bill + Decimal("0.01"),
                "Wallet quote does not reflect the first gate's stable posted bill")
    return {"wallet_credits": str(current), "wallet_at_utc": observed_at,
            "protected_credits": str(reserve),
            "minimum_protected_credits": str(minimum),
            "prior_v5_screen_unsettled_hold_credits":
                str(PRIOR_V5_SCREEN_UNSETTLED_HOLD),
            "first_gate_posted_bill_credits":
                str(first_gate_posted_bill) if first_gate_posted_bill is not None else None,
            "screen_ceiling_credits": str(SCREEN_CAP),
            "uncommitted_after_ceiling_credits": str(current - reserve - SCREEN_CAP),
            "provider_dollar_autostop": False}


def checked_project(client: Client) -> None:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    source_checkpoint(client, PROJECT_ID)


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple], str]:
    spec = client.specs.retrieve(bench_id)
    require(spec.agent_id == PROJECT_ID and spec.name == SCREEN.name and
            spec.description == SCREEN.description and
            client.specs.retrieve_readiness(bench_id).ready,
            "Seeded spec differs or is not ready")
    expected = {(item.split, item.name): item for item in TASKS}
    mapping, seen, runtimes = {}, set(), set()
    for item in client.specs.tasks.list(bench_id, limit=100):
        key = (item.split, item.label)
        local = expected.get(key)
        require(local is not None and key not in seen and item.task_id and
                item.task_id not in mapping and item.runtime_id and
                item.build_status == "ready" and
                item.run_command == local.run_command and
                {tag.label for tag in item.task_categories or []} == set(local.tags),
                f"Uploaded seeded task differs: {item.label}")
        seen.add(key)
        runtimes.add(item.runtime_id)
        mapping[item.task_id] = task_identity(local)
    require(seen == set(expected) and len(mapping) == len(TASKS) and
            len(runtimes) == 1,
            "Seeded spec has missing tasks or mixed runtimes")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and bool(runtime[0].content_hash),
            "Seeded runtime content hash missing")
    return mapping, runtime[0].content_hash


def replay_native(item, detail, task_key: tuple[str, str, int, int]) -> dict:
    split, source, source_id, repeat_index = task_key
    state = pinned_state(split, source, source_id)
    game = game_from_state(state)
    state_sha = public_state_sha256(game)
    seed = presentation_seed(state_sha, repeat_index)
    require(state_sha == state["state_sha256"], "Pinned public state changed")
    require(item.status == "completed" and item.termination_reason == "ENV_DONE" and
            item.reward is not None and detail.trajectory_id == item.trajectory_id and
            len(detail.steps or []) == 1 and not detail.steps[0].has_error,
            "Native seeded shot has an incomplete or non-ENV_DONE ending")
    messages = detail.steps[0].messages or []
    require(len(messages) == 3 and
            [message.role for message in messages] ==
            ["system", "user", "assistant"] and
            messages[0].content == SYSTEM_PROMPT and
            messages[1].content == observation(game, state["shot_index"],
                                               repeat_index) and
            isinstance(messages[2].content, str),
            "Native seeded prompt or actor reply differs from frozen protocol")
    components = detail.reward_components or []
    require(len(components) == 1 and components[0].name == REWARD_NAME and
            components[0].explanation is not None,
            "Missing seeded native reward component")
    grade = grade_response(messages[2].content, state)
    expected = {"source": source, "source_task_id": source_id,
                "split": split, "repeat_index": repeat_index,
                "scenario": state["scenario"], "state_sha256": state_sha,
                "presentation_seed": seed, **grade.summary()}
    expected = json.loads(json.dumps(expected))
    require(json.loads(components[0].explanation) == expected and
            math.isclose(float(item.reward), grade.reward, abs_tol=1e-6) and
            math.isclose(float(components[0].value), grade.reward, abs_tol=1e-6),
            "Native seeded reward differs from physical Game.play replay")
    action = (parse_shot(messages[2].content, state).payload
              if grade.schema_valid else None)
    return {"trajectory_id": item.trajectory_id, "split": split,
            "source": source, "source_task_id": source_id,
            "repeat_index": repeat_index, "scenario": state["scenario"],
            "state_sha256": state_sha, "presentation_seed": seed,
            "reward": grade.reward, "winner": grade.winner,
            "schema_valid": grade.schema_valid,
            "first_shot_foul": grade.kind == "first_shot_foul",
            "action": action}


def signal_summary(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["source"], row["source_task_id"])].append(row)
    expected = {row[:3] for row in PINNED}
    require(len(rows) == SAMPLE_ROLLOUTS and set(groups) == expected and
            len({row["trajectory_id"] for row in rows}) == SAMPLE_ROLLOUTS,
            "Mini-screen lacks 32 distinct native trajectories")
    per_state = []
    for key in sorted(groups):
        group = groups[key]
        state = pinned_state(*key)
        require(len(group) == 4 and
                {row["repeat_index"] for row in group} == set(range(4)) and
                all(row["state_sha256"] == state["state_sha256"] and
                    row["scenario"] == state["scenario"] and
                    row["presentation_seed"] ==
                    presentation_seed(state["state_sha256"], row["repeat_index"])
                    for row in group),
                "Mini-screen repeats or public presentation seeds differ")
        valid = [row for row in group if row["schema_valid"]]
        clean = [row for row in valid if not row["first_shot_foul"]]
        distinct = len({json.dumps(row["action"], sort_keys=True)
                        for row in valid})
        spread = ((max(row["reward"] for row in clean) -
                   min(row["reward"] for row in clean))
                  if len(clean) >= 2 else 0.0)
        winners = {row["winner"] for row in clean}
        per_state.append({"split": key[0], "source": key[1],
                          "source_task_id": key[2],
                          "scenario": state["scenario"],
                          "schema_valid": len(valid),
                          "first_shot_fouls": sum(row["first_shot_foul"] for row in group),
                          "clean_shots": len(clean),
                          "distinct_valid_actions": distinct,
                          "clean_hybrid_reward_spread": round(spread, 6),
                          "clean_material_variation": spread >= .02,
                          "clean_terminal_winner_variation":
                              {state["turn"], 1 - state["turn"]} <= winners})
    valid_count = sum(row["schema_valid"] for row in rows)
    foul_count = sum(row["first_shot_foul"] for row in rows)
    material = [row for row in per_state if row["clean_material_variation"]]
    hard = next(row for row in per_state if row["scenario"] == "hard_no_clear")
    gates = {
        "all_32_native_env_done_and_physically_replayed": len(rows) == 32,
        "at_least_31_schema_valid_and_four_seeds_per_table": valid_count >= 31,
        "at_least_four_tables_with_distinct_valid_actions":
            sum(row["distinct_valid_actions"] >= 2 for row in per_state) >= 4,
        "two_clean_reward_spreads_including_one_winner_change":
            len(material) >= 2 and
            any(row["clean_terminal_winner_variation"] for row in material),
        "at_most_six_fouls_and_clean_hard_case":
            foul_count <= 6 and hard["clean_shots"] >= 1,
    }
    return {"native_rollouts": len(rows), "schema_valid": valid_count,
            "first_shot_fouls": foul_count,
            "tables_with_distinct_valid_actions": sum(
                row["distinct_valid_actions"] >= 2 for row in per_state),
            "clean_material_tables": len(material),
            "per_state": per_state, "gates": gates,
            "passes": all(gates.values())}


def diagnostic_audit(client: Client, diagnostic_id: str) -> dict:
    require(client.diagnostics.get_status(diagnostic_id).status == "completed",
            "Seeded diagnostic has not completed")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    require(report.benchmark_diagnostic_id == diagnostic_id and
            report.status == "completed" and report.eval_run_id and
            not report.failure and report.base_model_slug == MODEL and
            len(report.tasks or []) == 1,
            "Seeded diagnostic did not finish one model task")
    item = report.tasks[0]
    detail = client.trajectories.retrieve(item.trajectory_id,
                                          include_steps=True,
                                          include_reward_components=True)
    return replay_native(item, detail, task_identity(TASKS[0]))


def sample_report(client: Client, bench_id: str, eval_id: str) -> dict:
    mapping, cloud_hash = verify_spec(client, bench_id)
    run = client.evals.runs.retrieve(eval_id)
    choice = run.task_selection
    require(run.status == "completed" and run.agent_id == PROJECT_ID and
            run.bench_id == bench_id and run.base_model_slug == MODEL and
            run.parent_checkpoint_id == SOURCE_CHECKPOINT_ID and
            run.total_rollouts == SAMPLE_ROLLOUTS and choice is not None and
            choice.split == "all" and choice.selected_task_count == len(TASKS) and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in EVAL_OPTIONS.items()),
            "Sample eval differs from pinned step49 temp1 mini-screen")
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    require(progress.total_rollouts == 32 and progress.terminal_rollouts == 32 and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == 32 and
            all(getattr(live, key, None) == 0 for key in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts")),
            "Sample eval has missing, failed, or unfinished attempts")
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id, limit=100))
    items = list(client.trajectories.list(eval_run_id=eval_id, limit=100))
    reward_by_id = {item.trajectory_id: item for item in rewards}
    require(len(rewards) == len(items) == 32 and len(reward_by_id) == 32 and
            {item.trajectory_id for item in rewards} ==
            {item.trajectory_id for item in items} and
            Counter(item.task_id for item in items) ==
            {task_id: 1 for task_id in mapping},
            "Mini-screen lacks one unique trajectory per seeded task")

    def audit_item(item) -> dict:
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = replay_native(item, detail, mapping[item.task_id])
        native = reward_by_id[item.trajectory_id]
        require(native.task_id == item.task_id and
                math.isclose(float(native.reward), row["reward"], abs_tol=1e-6),
                "Eval reward record differs from physical replay")
        return row

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(audit_item, items))
    require(run.reward_mean is not None and
            math.isclose(float(run.reward_mean),
                         math.fsum(row["reward"] for row in rows) / 32,
                         abs_tol=1e-5),
            "Eval mean differs from physical replay")
    return {"version": "seeded-v5-native-mini-screen-v1",
            "bench_id": bench_id, "eval_id": eval_id,
            "checkpoint_id": SOURCE_CHECKPOINT_ID,
            "cloud_runtime_content_hash": cloud_hash,
            "runtime_sha256": staged_digest(),
            "summary": signal_summary(rows),
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "diagnose", "diagnostic-report",
                                            "upload", "submit", "status", "report"))
    parser.add_argument("--wallet-credits")
    parser.add_argument("--wallet-at-utc")
    parser.add_argument("--protected-credits")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps({"identity": identity(),
                          "pinned": PINNED, "tasks": len(TASKS),
                          "options": EVAL_OPTIONS,
                          "screen_ceiling_credits": str(SCREEN_CAP),
                          "prior_v5_screen_unsettled_hold_credits":
                              str(PRIOR_V5_SCREEN_UNSETTLED_HOLD),
                          "minimum_protected_before_first_gate_settles":
                              str(MIN_PROTECTED_UNSETTLED),
                          "minimum_protected_after_first_gate_settles":
                              str(MIN_PROTECTED_RECONCILED),
                          "no_cloud_resource_created": True}, indent=2))
        return
    saved = checked_state()
    client = checked_client()
    checked_project(client)
    first_gate_bill = None
    if args.command in {"diagnose", "upload", "submit"}:
        # Reuse the independently audited first-gate bill reconciliation.
        # If it is incomplete or stale, retain the full unsettled 69-credit
        # hold rather than trusting a caller-supplied low reserve.
        from hybrid_continuation_gate_v16_run import (
            read_state as read_continuation_gate_state,
            reconciled_pilot_bill)
        try:
            first_gate_bill = reconciled_pilot_bill(
                client, read_continuation_gate_state())
        except RuntimeError:
            first_gate_bill = None
        budget = budget_guard(args.wallet_credits, args.wallet_at_utc,
                              args.protected_credits,
                              first_gate_posted_bill=first_gate_bill)
    else:
        budget = None
    links = PlatformLinks(ORG)
    if args.command == "diagnose":
        with locked_state():
            saved = checked_state()
            require(not saved.get("diagnostic_submitted") or
                    saved.get("diagnostic_id"),
                    "Ambiguous diagnostic receipt; inspect provider before retry")
            if saved.get("diagnostic_id"):
                print(json.dumps({"diagnostic_id": saved["diagnostic_id"],
                                  "existing": True}, indent=2))
                return
            saved["diagnostic_submitted"] = True
            write_state(saved)
        with tempfile.TemporaryDirectory(prefix="pool-seeded-mini-diagnostic-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before seeded diagnostic")
            task = TASKS[0].model_copy(update={"runtime": DockerfileBuild("Dockerfile")})
            receipt = start_task_diagnostic(
                client, task, agent_id=PROJECT_ID, root=root,
                base_model_slug=MODEL,
                options={key: value for key, value in EVAL_OPTIONS.items()
                         if not key.startswith("val_")})
        with locked_state():
            saved = checked_state()
            require(saved.get("diagnostic_submitted") and not saved.get("diagnostic_id"),
                    "Diagnostic claim changed")
            saved["diagnostic_id"] = receipt.benchmark_diagnostic_id
            saved["budget_quote"] = budget
            write_state(saved)
        print(json.dumps({"diagnostic_id": saved["diagnostic_id"],
                          "budget": budget}, indent=2))
        return
    if args.command == "diagnostic-report":
        require(saved.get("diagnostic_id"), "No seeded diagnostic receipt")
        print(json.dumps(diagnostic_audit(client, saved["diagnostic_id"]), indent=2))
        return
    if args.command == "upload":
        require(saved.get("diagnostic_id"), "Seeded diagnostic required before upload")
        diagnostic_audit(client, saved["diagnostic_id"])
        if saved.get("bench_id"):
            print(json.dumps({"bench_id": saved["bench_id"],
                              "existing": True}, indent=2))
            return
        with tempfile.TemporaryDirectory(prefix="pool-seeded-mini-upload-") as folder:
            root = stage_runtime(folder)
            require(runtime_digest(root) == saved["runtime_sha256"],
                    "Runtime changed before seeded upload")
            operation = start_push(client, SCREEN, agent_id=PROJECT_ID, root=root,
                                   build_images=True,
                                   idempotency_key=request_key("upload", saved["runtime_sha256"]))
            result = operation.result(timeout=45 * 60)
            bench_id = result.status.bench_id
            require(bool(bench_id), "Seeded upload finished without spec ID")
        _, cloud_hash = verify_spec(client, bench_id)
        saved = checked_state()
        saved["bench_id"] = bench_id
        saved["cloud_runtime_content_hash"] = cloud_hash
        saved["budget_quote"] = budget
        write_state(saved)
        print(json.dumps({"bench_id": bench_id,
                          "url": links.spec(PROJECT_ID, bench_id)}, indent=2))
        return
    if args.command == "submit":
        require(saved.get("diagnostic_id") and saved.get("bench_id"),
                "Diagnostic and uploaded spec required before submit")
        diagnostic_audit(client, saved["diagnostic_id"])
        _, cloud_hash = verify_spec(client, saved["bench_id"])
        require(cloud_hash == saved.get("cloud_runtime_content_hash"),
                "Cloud runtime changed before seeded sample")
        if saved.get("eval_id"):
            print(json.dumps({"eval_id": saved["eval_id"],
                              "existing": True}, indent=2))
            return
        receipt = client.evals.create(
            bench_id=saved["bench_id"], base_model_slug=MODEL,
            parent_checkpoint_id=SOURCE_CHECKPOINT_ID,
            task_split="all", options=EVAL_OPTIONS,
            display_name="V5 seeded presentation mini-screen, 8x4 temp1",
            idempotency_key=request_key(f"sample/{saved['bench_id']}",
                                        saved["runtime_sha256"]))
        saved["eval_id"] = receipt.eval_run_id
        saved["budget_quote"] = budget
        write_state(saved)
        print(json.dumps({"eval_id": saved["eval_id"],
                          "url": links.evaluation(saved["eval_id"]),
                          "budget": budget}, indent=2))
        return
    if args.command == "status":
        result = {"bench_id": saved.get("bench_id"),
                  "eval_id": saved.get("eval_id"),
                  "diagnostic_id": saved.get("diagnostic_id")}
        if saved.get("diagnostic_id"):
            result["diagnostic_status"] = client.diagnostics.get_status(
                saved["diagnostic_id"]).status
        if saved.get("eval_id"):
            progress = client.evals.runs.progress(saved["eval_id"])
            result["evaluation"] = {
                "status": progress.status, "terminal": progress.terminal_rollouts,
                "remaining": progress.remaining_rollouts,
                "total": progress.total_rollouts,
                "url": links.evaluation(saved["eval_id"])}
        print(json.dumps(result, indent=2))
        return
    require(saved.get("bench_id") and saved.get("eval_id"),
            "No submitted seeded mini-screen")
    require(not REPORT.exists(), "Refusing to overwrite seeded mini-screen report")
    report = sample_report(client, saved["bench_id"], saved["eval_id"])
    require(report["cloud_runtime_content_hash"] ==
            saved.get("cloud_runtime_content_hash") and
            report["runtime_sha256"] == saved["runtime_sha256"],
            "Seeded runtime differs from submitted runtime")
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    saved["report_sha256"] = hashlib.sha256(REPORT.read_bytes()).hexdigest()
    write_state(saved)
    print(json.dumps({"report": str(REPORT.resolve()),
                      "summary": report["summary"],
                      "url": links.evaluation(saved["eval_id"])}, indent=2))


if __name__ == "__main__":
    main()
