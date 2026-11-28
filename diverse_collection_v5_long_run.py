"""Guarded 80-step broad v5 GSPO stage; no cloud work on import or plan.

The paid upload/train commands require a passing 432-shot native v5 screen,
a completed strict 200-game v14 checkpoint match, posted bills, and a fresh
sf-hackathon wallet quote. Training uses all 6,204 v5 train tasks. Prefer all
312 held-out validation tasks; if their conservative projection exceeds the
100-credit hold, use 64 sampled validation tasks plus an explicit separate
3-credit stratified checkpoint-evaluation reserve. Trajectory provides no
provider-side dollar or total rollout auto-stop.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec
from trajectory.lib import DockerfileBuild, get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (MODEL, ORG, SOURCE_CHECKPOINT_ID,
                              SOURCE_TRAINING_ID, checked_client,
                              posted_costs, source_checkpoint)
from diverse_collection_v3_pilot import amount, fresh_wallet, require
from diverse_collection_v4_pilot import (STATE as PILOT_STATE,
                                         verify_existing_run as verify_v4_pilot)
from diverse_collection_v5.packaging import stage_runtime
from diverse_collection_v5.selection import V6_SCENARIOS, source_references
from diverse_collection_v5.spec import SPEC_NAME, build_spec
from diverse_collection_v5_screen import (DIAGNOSTICS, REPORT as SCREEN_REPORT,
                                           SAMPLE_ROLLOUTS, audit_diagnostics,
                                           checked_state, replay_native,
                                           sample_report)
from hybrid_checkpoint_gate_v14.report import promotion_summary
from hybrid_checkpoint_gate_v14.spec import OPTIONS as MATCH_OPTIONS
from hybrid_checkpoint_gate_v14_run import (PILOT_ID, STATE as MATCH_STATE,
                                             REPORT as MATCH_REPORT,
                                             checked_candidate)
from diverse_collection_v3_pilot import PROJECT_ID


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-diverse-v5-long-state.json"
FULL_SPEC = build_spec()
TRAIN_COUNT = 6204
TEST_COUNT = 312
STEPS = 80
BATCH = 2
GROUP = 8
NOMINAL_TRAIN_ROLLOUTS = STEPS * BATCH * GROUP
TRAIN_ATTEMPT_ALLOWANCE = 20 * NOMINAL_TRAIN_ROLLOUTS
VAL_INTERVAL = 40
VAL_ROUNDS_ALLOWANCE = 3  # step 0, 40, 80
PRICE_MULTIPLIER = Decimal("3")
OPTIMIZER_ALLOWANCE = Decimal("10")
LONG_STAGE_CAP = Decimal("100")
STRATIFIED_EVAL_RESERVE = Decimal("3")
STRATIFIED_SPEC_NAME = f"{SPEC_NAME}-posttrain-stratified64"
STRATIFIED_REPORT = ROOT / "diverse_v5_posttrain_stratified64_report.json"
PILOT_CAP = Decimal("70")
SCREEN_CAP = Decimal("2")
WALLET_HOLDS = Decimal("509.3128")
SCREEN_GATES = frozenset({
    "all_432_native_env_done", "at_least_95_percent_schema_valid",
    "at_least_12_train_joint_clean_signal", "train_joint_spans_5_v6_strata",
    "at_least_5_test_joint_clean_signal", "test_joint_spans_3_v6_strata",
    "physical_defense_in_train_and_test_safety",
    "useful_side_spin_in_train_and_test_position",
})

require(FULL_SPEC.name == SPEC_NAME and
        Counter(task.split for task in FULL_SPEC.tasks) ==
        {"train": TRAIN_COUNT, "test": TEST_COUNT},
        "The broad v5 default manifest changed")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def options(mode: str) -> dict:
    require(mode in {"full312", "sample64"}, "Unknown validation mode")
    count = TEST_COUNT if mode == "full312" else 64
    return {
        "reasoning_effort": "off", "temperature": 1.0, "top_p": 1.0,
        "max_output_tokens_per_turn": 1024,
        "max_output_tokens_per_trajectory": 4096,
        "max_turns_per_trajectory": 4,
        "trajectory_timeout_seconds": 3600,
        "algorithm": "gspo", "num_steps": STEPS,
        "batch_size": BATCH, "group_size": GROUP,
        "max_concurrent_trajectories": 16,
        "learning_rate": 1e-5, "lr_warmup_steps": 4,
        "lr_hold_steps": STEPS, "lr_min_ratio": .1,
        "val_interval_steps": VAL_INTERVAL,
        "val_num_tasks": count, "val_trajectories_per_task": 1,
        "val_max_concurrent_trajectories": 8,
        "val_reasoning_effort": "off", "val_temperature": 0.0,
        "val_top_p": 1.0,
        "val_max_output_tokens_per_turn": 1024,
        "val_max_output_tokens_per_trajectory": 4096,
        "val_max_turns_per_trajectory": 4,
        "val_trajectory_timeout_seconds": 3600,
        "load_weights_only": True,
    }


def options_sha(mode: str) -> str:
    return _sha(json.dumps(options(mode), sort_keys=True,
                           separators=(",", ":")).encode())


def stratified64() -> list[tuple[str, str, int]]:
    """Audit target for sample64 mode: four per v6 stratum and four rare v1."""
    refs = source_references("test")
    selected = []
    for scenario in V6_SCENARIOS:
        rows = [row for row in refs if row["source"] == "v6" and
                row["scenario"] == scenario]
        require(len(rows) >= 4, f"V5 heldout stratum {scenario} is incomplete")
        selected.extend(("v6", scenario, row["source_task_id"]) for row in rows[:4])
    for scenario in ("safety", "position"):
        rows = [row for row in refs if row["source"] == "v1" and
                row["scenario"] == scenario]
        require(len(rows) >= 2, f"V5 rare heldout {scenario} is incomplete")
        selected.extend(("v1", scenario, row["source_task_id"]) for row in rows[:2])
    require(len(selected) == 64 and len(set(selected)) == 64,
            "The separate stratified checkpoint set is not 64 unique tasks")
    return selected


def stratified_spec() -> BenchmarkSpec:
    wanted = {(source, source_id) for source, _scenario, source_id in stratified64()}
    selected = [task for task in FULL_SPEC.tasks if task.split == "test" and
                (task.name.split("-")[2], int(task.name.split("-")[3])) in wanted]
    require(len(selected) == 64 and len({task.name for task in selected}) == 64,
            "Stratified64 spec did not select every held-out task")
    return BenchmarkSpec(
        name=STRATIFIED_SPEC_NAME,
        description=("Deterministic held-out v5 one-shot checkpoint evaluation: "
                     "four physical tables from every v6 stratum plus two v1 "
                     "safety and two v1 position tables. Same full-control "
                     "v3 action, public v14 prompt, guarded physics, and "
                     "corrected physical reward as the broad training spec."),
        runtime=DockerfileBuild("Dockerfile"), tasks=selected)


STRATIFIED_EVAL_OPTIONS = {
    "reasoning_effort": "off", "temperature": 0.0, "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 4096,
    "max_turns_per_trajectory": 4,
    "trajectory_timeout_seconds": 3600,
    "val_num_tasks": 64, "val_trajectories_per_task": 1,
    "val_max_concurrent_trajectories": 8,
}


def plan() -> dict:
    # Plan is local-only, and must not claim that the screen or game gate passed.
    return {"organization": ORG, "model": MODEL, "spec_name": SPEC_NAME,
            "train_tasks": TRAIN_COUNT, "test_tasks": TEST_COUNT,
            "steps": STEPS, "nominal_train_rollouts": NOMINAL_TRAIN_ROLLOUTS,
            "train_attempt_allowance": TRAIN_ATTEMPT_ALLOWANCE,
            "validation": {mode: {"tasks_per_round": options(mode)["val_num_tasks"],
                                  "rollout_allowance": 2 * VAL_ROUNDS_ALLOWANCE *
                                                       options(mode)["val_num_tasks"],
                                  "options_sha256": options_sha(mode)}
                           for mode in ("full312", "sample64")},
            "sample64_separate_stratified_eval_reserve_credits":
                str(STRATIFIED_EVAL_RESERVE),
            "sample64_checkpoint_eval_task_count": len(stratified_spec().tasks),
            "long_stage_cap_credits": str(LONG_STAGE_CAP),
            "provider_dollar_or_rollout_autostop": False,
            "requires_passing_v5_native_screen": True,
            "requires_completed_v14_200_game_gate": True,
            "no_cloud_resource_created": True}


def read_state() -> dict:
    value = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(isinstance(value, dict), "V5 long-stage state is malformed")
    for key, expected in (("organization", ORG), ("model", MODEL),
                          ("spec_name", SPEC_NAME)):
        require(value.get(key, expected) == expected, f"Saved long-stage {key} changed")
    return value


def write_state(value: dict) -> None:
    value.update(organization=ORG, model=MODEL, spec_name=SPEC_NAME)
    temporary = STATE.with_name(STATE.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def staged_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-v5-long-plan-") as folder:
        root = stage_runtime(folder)
        from decision_v11_run import runtime_digest
        return runtime_digest(root)


def screen_identity() -> dict:
    saved = checked_state()
    require(saved.get("bench_id") and saved.get("eval_id") and
            saved.get("cloud_runtime_content_hash") and
            saved.get("sample_report_sha256") and SCREEN_REPORT.is_file(),
            "V5 native screen is incomplete")
    require(saved["runtime_sha256"] == staged_digest(),
            "V5 runtime differs from the screened physical image")
    raw = SCREEN_REPORT.read_bytes()
    require(_sha(raw) == saved["sample_report_sha256"],
            "V5 native screen report changed")
    local = json.loads(raw)
    summary = local.get("summary", {})
    require(local.get("version") == "diverse-v5-native-screen-v1" and
            local.get("bench_id") == saved["bench_id"] and
            local.get("eval_id") == saved["eval_id"] and
            local.get("checkpoint_id") == SOURCE_CHECKPOINT_ID and
            local.get("runtime_sha256") == saved["runtime_sha256"] and
            local.get("cloud_runtime_content_hash") ==
            saved["cloud_runtime_content_hash"] and
            summary.get("native_rollouts") == SAMPLE_ROLLOUTS and
            len(local.get("rows", [])) == SAMPLE_ROLLOUTS and
            set(summary.get("gates", {})) == SCREEN_GATES and
            all(value is True for value in summary["gates"].values()) and
            summary.get("passes") is True,
            "V5 native screen failed its fixed eight-signal gate")
    return saved | {"report": local}


def verify_screen(client) -> dict:
    """Re-audit all 432 provider turns and physical rewards before spending."""
    screened = screen_identity()
    saved = {key: value for key, value in screened.items() if key != "report"}
    fresh = sample_report(client, saved["bench_id"], saved["eval_id"])
    require(fresh == screened["report"] and
            fresh["summary"]["passes"] is True,
            "Fresh v5 native replay differs from the passing pinned report")
    return saved


def verified_match_decision(client) -> dict:
    """The independent 200-game result chooses pilot weights or step49."""
    gate = json.loads(MATCH_STATE.read_text())
    record = gate.get("reports", {}).get("confirm", {})
    path = MATCH_REPORT["confirm"]
    require(path.is_file() and record.get("sha256") == _sha(path.read_bytes()),
            "Completed v14 confirmation report is required")
    report = json.loads(path.read_text())
    candidate = gate.get("candidate_checkpoint_id")
    require(gate.get("organization") == ORG and
            gate.get("project_id") == PROJECT_ID and
            gate.get("pilot_id") == PILOT_ID and
            gate.get("step49_checkpoint_id") == SOURCE_CHECKPOINT_ID and
            candidate and candidate != SOURCE_CHECKPOINT_ID and
            record.get("eval_id") == report.get("run_id") and
            record.get("checkpoint_id") == candidate and
            report.get("candidate_checkpoint_id") == candidate and
            report.get("native_env_done") == 200 and
            report.get("failed_rollouts") == 0 and
            len(report.get("rows", [])) == 200 and
            report.get("bench_id") == gate.get("specs", {}).get("confirm", {}).get("bench_id") and
            report.get("runtime_content_hash") == gate["specs"]["confirm"].get(
                "cloud_runtime_content_hash"),
            "V14 confirmation identity differs from its pinned candidate")
    native_promotion = promotion_summary(report["rows"], stage="confirm")
    require(native_promotion == report.get("promotion"),
            "V14 promotion summary differs from exact paired games")
    run = client.evals.runs.retrieve(report["run_id"])
    progress = client.evals.runs.progress(report["run_id"])
    live = progress.live
    require(run.status == "completed" and run.agent_id == gate["project_id"] and
            run.bench_id == report["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == candidate and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in MATCH_OPTIONS.items()) and
            progress.total_rollouts == 200 and
            progress.terminal_rollouts == 200 and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == 200 and live.failed_rollouts == 0,
            "V14 confirmation is not the completed pinned same-prompt match")
    passed = native_promotion["predeclared_checkpoint_promotion_gate"]["passed"]
    if passed:
        checked_candidate(client, gate, candidate)
        source_id, source_training_id = candidate, PILOT_ID
    else:
        source_checkpoint(client, gate["project_id"])
        source_id, source_training_id = SOURCE_CHECKPOINT_ID, SOURCE_TRAINING_ID
    return {"source_checkpoint_id": source_id,
            "source_training_id": source_training_id,
            "v14_confirm_eval_id": report["run_id"],
            "v14_candidate_checkpoint_id": candidate,
            "v14_candidate_promoted": bool(passed),
            "v14_confirm_report_sha256": record["sha256"]}


def posted_screen_and_pilot_costs(client, screened: dict) -> dict:
    _total, by_run = posted_costs(client)
    rows = audit_diagnostics(client, screened)
    bills = [amount(by_run.get(row["eval_run_id"], 0)) for row in rows]
    sample = amount(by_run.get(screened["eval_id"], 0))
    pilot = amount(by_run.get(PILOT_ID, 0))
    require(len(bills) == len(DIAGNOSTICS) and all(bill > 0 for bill in bills) and
            sample > 0 and pilot > 0 and
            sum(bills, Decimal(0)) + sample <= SCREEN_CAP and pilot <= PILOT_CAP,
            "V5 screen or v4 pilot posted bills are missing or exceed holds")
    pilot_run = client.rl.runs.retrieve(PILOT_ID)
    verify_v4_pilot(pilot_run, json.loads(PILOT_STATE.read_text()))
    require(pilot_run.status in {"succeeded", "cancelled", "failed"},
            "V4 pilot must be terminal before another training stage")
    # Screened model calls and diagnostics use the same one-shot physical v5
    # harness. The largest observed per-response charge anchors 3x pricing.
    return {"unit_credits": max(sample / SAMPLE_ROLLOUTS, max(bills)),
            "sample_bill_credits": sample,
            "diagnostic_total_credits": sum(bills, Decimal(0)),
            "pilot_bill_credits": pilot,
            "by_run": by_run}


def projection(unit: Decimal, mode: str) -> dict:
    val_attempts = 2 * VAL_ROUNDS_ALLOWANCE * options(mode)["val_num_tasks"]
    train_estimate = (PRICE_MULTIPLIER * unit *
                      (TRAIN_ATTEMPT_ALLOWANCE + val_attempts) +
                      OPTIMIZER_ALLOWANCE)
    separate_eval = STRATIFIED_EVAL_RESERVE if mode == "sample64" else Decimal(0)
    total = train_estimate + separate_eval
    return {"mode": mode, "unit_credits": str(unit),
            "train_attempt_allowance": TRAIN_ATTEMPT_ALLOWANCE,
            "validation_attempt_allowance": val_attempts,
            "price_multiplier": str(PRICE_MULTIPLIER),
            "optimizer_allowance_credits": str(OPTIMIZER_ALLOWANCE),
            "training_projection_credits": str(train_estimate),
            "separate_stratified_eval_reserve_credits": str(separate_eval),
            "combined_projection_credits": str(total),
            "stage_cap_credits": str(LONG_STAGE_CAP),
            "passes": total <= LONG_STAGE_CAP,
            "validation_is_guaranteed_stratified": mode == "full312",
            "provider_dollar_or_rollout_autostop": False}


def choose_mode(unit: Decimal) -> dict:
    full = projection(unit, "full312")
    if full["passes"]:
        return full
    small = projection(unit, "sample64")
    require(small["passes"],
            "Even sampled validation plus separate stratified eval exceeds 100 credits")
    return small


def budget_quote(balance: object, checked_at: str | None,
                 cost: dict) -> dict:
    wallet = fresh_wallet(balance, checked_at)
    require(wallet >= WALLET_HOLDS and cost["passes"],
            "Fresh wallet or projected v5 long stage exceeds protected envelope")
    return {"wallet_balance_credits": str(wallet),
            "wallet_checked_at": checked_at,
            "protected_holds_credits": str(WALLET_HOLDS),
            "uncommitted_after_holds_credits": str(wallet - WALLET_HOLDS),
            "v5_stage_projection": cost,
            "posted_billing_ledger_not_subtracted_twice": True,
            "provider_dollar_or_rollout_autostop": False}


def verify_manifest(client, bench_id: str, manifest: BenchmarkSpec,
                    screen_cloud_hash: str) -> str:
    remote = client.specs.retrieve(bench_id)
    ready = client.specs.retrieve_readiness(bench_id)
    require(remote.agent_id == PROJECT_ID and
            remote.name == manifest.name and
            remote.description == manifest.description and ready.ready,
            "Uploaded v5 spec is not the exact ready project manifest")
    expected = {(task.split, task.name): task for task in manifest.tasks}
    seen, task_ids, runtimes = set(), set(), set()
    page = client.specs.tasks.list(bench_id, limit=200)
    while True:
        for task in page.items:
            key = task.split, task.label
            local = expected.get(key)
            require(local is not None and key not in seen and
                    task.run_command == local.run_command and
                    task.task_id and task.task_id not in task_ids and
                    task.runtime_id and
                    task.build_status == "ready" and
                    {tag.label for tag in task.task_categories or []} == set(local.tags),
                    f"Uploaded v5 task differs: {task.label}")
            seen.add(key)
            task_ids.add(task.task_id)
            runtimes.add(task.runtime_id)
        if not page.has_more:
            break
        require(page.next_cursor, "V5 task page has no cursor")
        page = page.get_next_page()
    require(seen == set(expected) and len(runtimes) == 1,
            "V5 manifest has missing or mixed-runtime tasks")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    require(len(runtime) == 1 and runtime[0].content_hash == screen_cloud_hash,
            "V5 cloud runtime differs from the physically screened image")
    return runtime[0].content_hash


def verify_full_spec(client, bench_id: str, screen_cloud_hash: str) -> str:
    return verify_manifest(client, bench_id, FULL_SPEC, screen_cloud_hash)


def request_key(name: str, identity: dict) -> str:
    encoded = json.dumps({"name": name, **identity}, sort_keys=True,
                         separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, f"{ORG}/v5-long/" + encoded))


def request_identity(screened: dict, source: dict, mode: str) -> dict:
    return {"screen_bench_id": screened["bench_id"],
            "screen_eval_id": screened["eval_id"],
            "screen_report_sha256": screened["sample_report_sha256"],
            "runtime_sha256": screened["runtime_sha256"],
            "cloud_runtime_content_hash": screened["cloud_runtime_content_hash"],
            **source, "validation_mode": mode,
            "train_options_sha256": options_sha(mode)}


def verify_existing_run(run, bench_id: str, identity: dict) -> None:
    expected = options(identity["validation_mode"])
    require(run.agent_id == PROJECT_ID and
            run.bench_id == bench_id and run.base_model_slug == MODEL and
            run.parent_checkpoint_id == identity["source_checkpoint_id"] and
            run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in expected.items()),
            "Existing v5 longer run differs from the pinned request")


def find_existing_run(client, bench_id: str, identity: dict):
    name = f"V5 broad GSPO80 {identity['validation_mode']} from {identity['source_checkpoint_id'][-8:]}"
    matches = [run for run in client.rl.runs.list(bench_id, limit=100)
               if run.display_name == name]
    require(len(matches) <= 1, "Multiple same-name v5 longer runs exist")
    if matches:
        verify_existing_run(matches[0], bench_id, identity)
        return matches[0]
    return None


def preflight(client, wallet_balance: object, wallet_checked_at: str | None) -> dict:
    screened = verify_screen(client)
    source = verified_match_decision(client)
    posted = posted_screen_and_pilot_costs(client, screened)
    match_bill = amount(posted["by_run"].get(source["v14_confirm_eval_id"], 0))
    require(match_bill > 0,
            "Independent v14 confirmation bill must post before longer training")
    chosen = choose_mode(posted["unit_credits"])
    quote = budget_quote(wallet_balance, wallet_checked_at, chosen)
    return {"identity": request_identity(screened, source, chosen["mode"]),
            "budget": quote,
            "posted_v5_sample_credits": str(posted["sample_bill_credits"]),
            "posted_v5_diagnostics_credits": str(posted["diagnostic_total_credits"]),
            "posted_v4_pilot_credits": str(posted["pilot_bill_credits"]),
            "posted_v14_confirm_credits": str(match_bill)}


def watchdog(client, saved: dict) -> dict:
    run_id = saved.get("training_run_id")
    require(run_id and saved.get("bench_id"), "No submitted v5 long run to watch")
    run = client.rl.runs.retrieve(run_id)
    verify_existing_run(run, saved["bench_id"], saved)
    progress = client.rl.runs.progress(run_id)
    attempts = list(client.trajectories.list(training_run_id=run_id, limit=100))
    _, by_run = posted_costs(client)
    posted = amount(by_run.get(run_id, 0))
    cost = saved.get("budget", {}).get("v5_stage_projection", {})
    require(cost.get("mode") == saved["validation_mode"] and
            cost.get("stage_cap_credits") == str(LONG_STAGE_CAP),
            "Submitted v5 run has no pinned budget projection")
    observed_allowance = (TRAIN_ATTEMPT_ALLOWANCE +
                          int(cost["validation_attempt_allowance"]))
    projected_to_date = (PRICE_MULTIPLIER * amount(cost["unit_credits"]) *
                         len(attempts) + OPTIMIZER_ALLOWANCE +
                         amount(cost["separate_stratified_eval_reserve_credits"]))
    breached = (len(attempts) > observed_allowance or
                posted > LONG_STAGE_CAP or projected_to_date > LONG_STAGE_CAP)
    return {"training_run_id": run_id, "status": run.status,
            "completed_steps": progress.completed_steps,
            "total_steps": progress.total_steps,
            "observed_rollouts": len(attempts),
            "trajectory_statuses": dict(Counter(item.status for item in attempts)),
            "posted_bill_credits": str(posted),
            "posted_bill_may_lag": True,
            "observed_rollout_allowance": observed_allowance,
            "conservative_observed_cost_credits": str(projected_to_date),
            "training_stage_cap_credits": str(LONG_STAGE_CAP),
            "breached": breached,
            "provider_dollar_or_rollout_autostop": False}


def final_checkpoint(client, saved: dict):
    require(saved.get("validation_mode") == "sample64" and
            saved.get("training_run_id") and saved.get("bench_id"),
            "The separate stratified evaluation applies only to sample64 training")
    run_id = saved["training_run_id"]
    run = client.rl.runs.retrieve(run_id)
    verify_existing_run(run, saved["bench_id"], saved)
    progress = client.rl.runs.progress(run_id)
    require(run.status == "succeeded" and progress.completed_steps == STEPS,
            "The 80-step v5 run must finish before checkpoint evaluation")
    matches = [checkpoint for checkpoint in client.rl.checkpoints.list(run_id)
               if checkpoint.step_index == STEPS and checkpoint.is_deployable]
    require(len(matches) == 1 and matches[0].training_run_id == run_id and
            matches[0].base_model_slug == MODEL,
            "No unique deployable final 80-step checkpoint")
    exact = client.rl.checkpoints.retrieve(run_id, step_index=STEPS)
    require(exact.checkpoint_id == matches[0].checkpoint_id,
            "Final optimizer step does not resolve to the selected weights")
    return matches[0]


def stratified_budget(client, saved: dict, wallet_balance: object,
                      wallet_checked_at: str | None) -> dict:
    checkpoint = final_checkpoint(client, saved)
    _, by_run = posted_costs(client)
    bill = amount(by_run.get(saved["training_run_id"], 0))
    require(bill > 0 and bill + STRATIFIED_EVAL_RESERVE <= LONG_STAGE_CAP,
            "Final v5 bill has not posted or leaves no stratified-eval reserve")
    wallet = fresh_wallet(wallet_balance, wallet_checked_at)
    remaining_holds = WALLET_HOLDS - bill
    require(wallet >= remaining_holds,
            "Fresh wallet does not cover remaining protected holds")
    return {"final_checkpoint_id": checkpoint.checkpoint_id,
            "posted_training_bill_credits": str(bill),
            "separate_stratified_eval_reserve_credits":
                str(STRATIFIED_EVAL_RESERVE),
            "wallet_balance_credits": str(wallet),
            "remaining_protected_holds_credits": str(remaining_holds),
            "wallet_quote_must_be_after_training_bill_posted": True,
            "posted_ledger_subtracted_again": False,
            "provider_dollar_or_rollout_autostop": False}


def verify_stratified_eval(client, saved: dict, checkpoint_id: str) -> None:
    record = saved.get("stratified", {})
    require(record.get("bench_id") and record.get("eval_id") and
            record.get("checkpoint_id") == checkpoint_id,
            "Saved stratified evaluation has another checkpoint")
    run = client.evals.runs.retrieve(record["eval_id"])
    selection = run.task_selection
    require(run.agent_id == PROJECT_ID and
            run.bench_id == record["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == checkpoint_id and
            run.training_run_id == saved["training_run_id"] and
            run.deployment_id is None and run.total_rollouts == 64 and
            selection is not None and selection.split == "test" and
            selection.selected_task_count == 64 and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in STRATIFIED_EVAL_OPTIONS.items()),
            "Existing stratified evaluation differs from pinned request")


def stratified_report(client, saved: dict) -> dict:
    record = saved.get("stratified", {})
    bench_id, eval_id, checkpoint_id = (record.get("bench_id"),
                                        record.get("eval_id"),
                                        record.get("checkpoint_id"))
    require(bench_id and eval_id and checkpoint_id,
            "The separate stratified checkpoint evaluation was not submitted")
    final = final_checkpoint(client, saved)
    require(final.checkpoint_id == checkpoint_id and
            verify_manifest(client, bench_id, stratified_spec(),
                            saved["cloud_runtime_content_hash"]) ==
            record.get("cloud_runtime_content_hash"),
            "Stratified checkpoint or runtime changed")
    run = client.evals.runs.retrieve(eval_id)
    selection = run.task_selection
    progress = client.evals.runs.progress(eval_id)
    live = progress.live
    require(run.status == "completed" and run.agent_id == PROJECT_ID and
            run.bench_id == bench_id and run.base_model_slug == MODEL and
            run.parent_checkpoint_id == checkpoint_id and
            run.training_run_id == saved["training_run_id"] and
            run.deployment_id is None and run.total_rollouts == 64 and
            selection is not None and selection.split == "test" and
            selection.selected_task_count == 64 and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in STRATIFIED_EVAL_OPTIONS.items()) and
            progress.total_rollouts == 64 and progress.terminal_rollouts == 64 and
            progress.remaining_rollouts == 0 and live is not None and
            live.scored_rollouts == 64 and live.failed_rollouts == 0 and
            live.cancelled_rollouts == 0,
            "Stratified checkpoint evaluation has missing or changed games")
    spec_tasks = client.specs.tasks.list(bench_id, split="test", limit=100)
    mapping = {}
    for task in spec_tasks:
        parts = task.label.split("-")
        require(len(parts) == 6 and parts[0] == "v5" and parts[1] == "test" and
                parts[4] == "repeat" and parts[5] == "00",
                "Stratified task identity changed")
        mapping[task.task_id] = ("test", parts[2], int(parts[3]), 0)
    require(len(mapping) == 64, "Stratified evaluation lacks 64 held-out tasks")
    rewards = list(client.evals.rewards.list_trajectory_rewards(eval_id, limit=100))
    attempts = list(client.trajectories.list(eval_run_id=eval_id, limit=100))
    reward_by_id = {item.trajectory_id: item for item in rewards}
    require(len(rewards) == len(attempts) == len(reward_by_id) == 64 and
            {item.task_id for item in attempts} == set(mapping),
            "Stratified evaluation lacks one unique native attempt per table")
    rows = []
    for item in attempts:
        require(item.status == "completed" and item.termination_reason == "ENV_DONE",
                "Stratified checkpoint attempt is not native ENV_DONE")
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        row = replay_native(item, detail, mapping[item.task_id])
        reward = reward_by_id[item.trajectory_id]
        require(reward.task_id == item.task_id and
                abs(float(reward.reward) - row["reward"]) <= 1e-6,
                "Stratified native reward differs from physical replay")
        rows.append(row)
    mean = sum(row["reward"] for row in rows) / 64
    require(run.reward_mean is not None and
            abs(float(run.reward_mean) - mean) <= 1e-5,
            "Stratified native aggregate differs from physical rewards")
    return {"eval_id": eval_id, "bench_id": bench_id,
            "checkpoint_id": checkpoint_id, "training_run_id": saved["training_run_id"],
            "native_env_done": 64, "failed_rollouts": 0,
            "mean_reward": round(mean, 6),
            "scenario_counts": dict(Counter(row["scenario"] for row in rows)),
            "rows": sorted(rows, key=lambda row: row["trajectory_id"])}


def posttrain_context(client, saved: dict) -> dict:
    """Recheck both hard gates and all identities before auxiliary spending."""
    require(saved.get("validation_mode") == "sample64" and saved.get("bench_id") and
            saved.get("training_run_id"),
            "No finished sample64 v5 run needs separate stratified evaluation")
    screened = verify_screen(client)
    source = verified_match_decision(client)
    identity = request_identity(screened, source, "sample64")
    require(all(saved.get(key) == value for key, value in identity.items()) and
            verify_full_spec(client, saved["bench_id"],
                             saved["cloud_runtime_content_hash"]) ==
            saved.get("full_cloud_runtime_content_hash"),
            "Full v5 run no longer matches screened runtime and v14 decision")
    return identity


def _write_report(value: dict) -> str:
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    temporary = STRATIFIED_REPORT.with_name(
        STRATIFIED_REPORT.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, STRATIFIED_REPORT)
    return _sha(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "preflight",
                                            "upload", "submit-long", "watchdog",
                                            "upload-stratified", "submit-stratified",
                                            "report-stratified"))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at")
    parser.add_argument("--cancel-on-limit", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read_state(), indent=2))
        return
    client = checked_client()
    links = PlatformLinks(ORG)
    if args.command == "watchdog":
        saved = read_state()
        snapshot = watchdog(client, saved)
        if args.cancel_on_limit and snapshot["breached"] and \
                snapshot["status"] not in {"succeeded", "failed", "cancelled"}:
            client.rl.runs.cancel(snapshot["training_run_id"])
            snapshot["cancellation_requested"] = True
        else:
            snapshot["cancellation_requested"] = False
        snapshot["url"] = links.training(snapshot["training_run_id"])
        print(json.dumps(snapshot, indent=2))
        return
    if args.command == "report-stratified":
        with locked_state():
            saved = read_state()
            posttrain_context(client, saved)
            report = stratified_report(client, saved)
            digest = _write_report(report)
            saved.setdefault("stratified", {})["report_sha256"] = digest
            write_state(saved)
        print(json.dumps({"report": str(STRATIFIED_REPORT),
                          "sha256": digest, "mean_reward": report["mean_reward"],
                          "native_env_done": 64}, indent=2))
        return
    require(args.wallet_balance is not None and args.wallet_checked_at,
            "Fresh provider wallet balance and timestamp are required")
    if args.command in {"upload-stratified", "submit-stratified"}:
        with locked_state():
            saved = read_state()
            identity = posttrain_context(client, saved)
            budget = stratified_budget(client, saved, args.wallet_balance,
                                       args.wallet_checked_at)
            checkpoint_id = budget["final_checkpoint_id"]
            record = saved.setdefault("stratified", {})
            require(record.get("checkpoint_id", checkpoint_id) == checkpoint_id,
                    "Separate evaluation is pinned to a different checkpoint")
            record["checkpoint_id"] = checkpoint_id
            if args.command == "upload-stratified":
                if not record.get("bench_id"):
                    with tempfile.TemporaryDirectory(
                            prefix="pool-v5-stratified-upload-") as folder:
                        root = stage_runtime(folder)
                        from decision_v11_run import runtime_digest
                        require(runtime_digest(root) == saved["runtime_sha256"],
                                "Stratified v5 runtime changed before upload")
                        if record.get("upload_operation_id"):
                            operation = get_operation(client,
                                                      record["upload_operation_id"])
                        else:
                            fresh_wallet(args.wallet_balance,
                                         args.wallet_checked_at)
                            operation = start_push(
                                client, stratified_spec(), agent_id=PROJECT_ID,
                                root=root, build_images=True,
                                idempotency_key=request_key(
                                    "upload-stratified", identity))
                            record["upload_operation_id"] = operation.id
                            write_state(saved)
                        result = operation.result(timeout=45 * 60)
                        record["bench_id"] = result.status.bench_id
                        write_state(saved)
                cloud_hash = verify_manifest(
                    client, record["bench_id"], stratified_spec(),
                    saved["cloud_runtime_content_hash"])
                record["cloud_runtime_content_hash"] = cloud_hash
                write_state(saved)
                print(json.dumps({"bench_id": record["bench_id"],
                                  "url": links.spec(PROJECT_ID,
                                                    record["bench_id"]),
                                  "budget": budget}, indent=2))
                return
            require(record.get("bench_id") and
                    verify_manifest(client, record["bench_id"],
                                    stratified_spec(),
                                    saved["cloud_runtime_content_hash"]) ==
                    record.get("cloud_runtime_content_hash"),
                    "Upload the exact stratified64 held-out spec first")
            if record.get("eval_id"):
                verify_stratified_eval(client, saved, checkpoint_id)
                existing = True
            else:
                fresh_wallet(args.wallet_balance, args.wallet_checked_at)
                receipt = client.evals.create(
                    bench_id=record["bench_id"], base_model_slug=MODEL,
                    parent_checkpoint_id=checkpoint_id, task_split="test",
                    options=STRATIFIED_EVAL_OPTIONS,
                    display_name="V5 GSPO80 stratified64 final checkpoint",
                    idempotency_key=request_key(
                        f"eval-stratified/{record['bench_id']}", identity))
                record["eval_id"] = receipt.eval_run_id
                write_state(saved)
                existing = False
            print(json.dumps({"eval_id": record["eval_id"], "existing": existing,
                              "url": links.evaluation(record["eval_id"]),
                              "budget": budget}, indent=2))
            return
    evidence = preflight(client, args.wallet_balance, args.wallet_checked_at)
    if args.command == "preflight":
        print(json.dumps({**evidence, "no_cloud_resource_created": True}, indent=2))
        return
    with locked_state():
        saved = read_state()
        identity = evidence["identity"]
        for key, value in identity.items():
            require(saved.get(key, value) == value,
                    f"Existing v5 long run is pinned to another {key}")
        saved.update(identity)
        saved["budget"] = evidence["budget"]
        if args.command == "upload":
            if not saved.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix="pool-v5-full-upload-") as folder:
                    root = stage_runtime(folder)
                    from decision_v11_run import runtime_digest
                    require(runtime_digest(root) == saved["runtime_sha256"],
                            "Full v5 runtime changed before upload")
                    if saved.get("upload_operation_id"):
                        operation = get_operation(client, saved["upload_operation_id"])
                    else:
                        fresh_wallet(args.wallet_balance, args.wallet_checked_at)
                        operation = start_push(
                            client, FULL_SPEC, agent_id=PROJECT_ID,
                            root=root, build_images=True,
                            idempotency_key=request_key("upload", identity))
                        saved["upload_operation_id"] = operation.id
                        write_state(saved)
                    result = operation.result(timeout=45 * 60)
                    saved["bench_id"] = result.status.bench_id
                    write_state(saved)
            cloud_hash = verify_full_spec(client, saved["bench_id"],
                                          saved["cloud_runtime_content_hash"])
            saved["full_cloud_runtime_content_hash"] = cloud_hash
            write_state(saved)
            print(json.dumps({"bench_id": saved["bench_id"],
                              "url": links.spec(PROJECT_ID,
                                                saved["bench_id"]),
                              **evidence}, indent=2))
            return
        require(saved.get("bench_id") and
                verify_full_spec(client, saved["bench_id"],
                                 saved["cloud_runtime_content_hash"]) ==
                saved.get("full_cloud_runtime_content_hash"),
                "Upload and verify the exact full v5 spec first")
        if saved.get("training_run_id"):
            run = client.rl.runs.retrieve(saved["training_run_id"])
            verify_existing_run(run, saved["bench_id"], identity)
            existing = True
        else:
            run = find_existing_run(client, saved["bench_id"], identity)
            if run is None:
                fresh_wallet(args.wallet_balance, args.wallet_checked_at)
                receipt = client.rl.train(
                    bench_id=saved["bench_id"], base_model_slug=MODEL,
                    parent_checkpoint_id=saved["source_checkpoint_id"],
                    options=options(saved["validation_mode"]),
                    display_name=(f"V5 broad GSPO80 {saved['validation_mode']} from "
                                  f"{saved['source_checkpoint_id'][-8:]}"),
                    idempotency_key=request_key(
                        f"train/{saved['bench_id']}", identity))
                saved["training_run_id"] = receipt.training_run_id
                existing = False
            else:
                saved["training_run_id"] = run.training_run_id
                existing = True
            write_state(saved)
        print(json.dumps({"training_run_id": saved["training_run_id"],
                          "existing": existing,
                          "url": links.training(saved["training_run_id"]),
                          **evidence,
                          "warning": "Cloud run is detached; local watchdog cannot run after laptop closes."},
                         indent=2))


if __name__ == "__main__":
    main()
