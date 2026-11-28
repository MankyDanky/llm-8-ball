"""Explicit, resumable exact-live-protocol gate for the pinned v4 pilot.

Import and ``plan`` are offline. Paid commands require ``--paid``, a checked
sf-hackathon wallet (fresh or the bounded 03:25 snapshot), and two stable v16
pilot/first-gate bill snapshots.
Confirmation is sealed until 16 native development games pass physical replay.
Its full stage allowance stays reserved while evaluation billing posts. This
file never changes the playable bot.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory.lib import DockerfileBuild, get_operation, start_push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from decision_v11_run import (ORG, checked_client, posted_costs,
                              source_checkpoint, verify_deployment)
from diverse_collection_v3_pilot import amount, require
from hybrid_checkpoint_gate_v14_run import (
    HISTORICAL_200_GAME_CREDITS, FROZEN_DEPLOYMENT_PER_GAME_PAD,
    PRICE_MULTIPLIER, checked_candidate as checked_pilot_candidate,
)
import hybrid_continuation_gate_v16_run as budget_v16
from hybrid_live_protocol_gate_v17.harness import (
    CANDIDATE_CHECKPOINT_ID, MODEL, PROJECT_ID, STEP49_CHECKPOINT_ID,
    STEP49_DEPLOYMENT_ID,
)
from hybrid_live_protocol_gate_v17.openings import (
    audit_prior_openings, game_identities,
)
from hybrid_live_protocol_gate_v17.packaging import runtime_digest, stage_runtime
from hybrid_live_protocol_gate_v17.report import (
    audit_case, evaluation_options, read_run, task_map,
)
from hybrid_live_protocol_gate_v17.spec import OPTIONS, SPEC_NAME, build_spec, task_spec
from trajectory_wallet_snapshot_v18 import checked_wallet as checked_protected_wallet


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-hybrid-live-protocol-gate-v17-state.json"
PILOT_ID = "trn_b07b1d247325418f84588877df4d80e2"
EXPECTED_RUNTIME = {
    "dev": "d566fa60622c9acb3ee01a4996566fb85c99cca601cbe1a8cb2c73695a371194",
    "confirm": "5a7e7335537d04568b6e72d294113daeca3151cd88ed1894ccd5ce4fa02bb645",
}
REPORT = {stage: ROOT / f"hybrid_live_protocol_gate_v17_{stage}_report.json"
          for stage in SPEC_NAME}
DIAGNOSTICS = {
    "post-0": ("post", 4_110_000_000, 0),
    "post-1": ("post", 4_110_000_000, 1),
    "break-0": ("break", 4_120_000_000, 0),
    "break-1": ("break", 4_120_000_000, 1),
}
STAGE_CAPS = {"diagnostic": Decimal("2"), "upload-dev": Decimal("2"),
              "submit-dev": Decimal("5"), "upload-confirm": Decimal("2"),
              "submit-confirm": Decimal("55")}
GATE_CAP = sum(STAGE_CAPS.values(), Decimal(0))
require(GATE_CAP == budget_v16.LIVE_PROTOCOL_GATE_HOLD == Decimal("66"),
        "v17 stage caps must equal the v16 reserved live gate hold")
V18_COLLECTION_HOLDS = Decimal("9")  # mining 4 + fixed-prompt screen 5


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, value: dict) -> str:
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(raw)
    os.replace(temporary, path)
    return _sha(raw)


@contextmanager
def locked_state():
    with STATE.with_name(STATE.name + ".lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_state() -> dict:
    saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(isinstance(saved, dict), "Gate state must be an object")
    for key, expected in (("organization", ORG), ("project_id", PROJECT_ID),
                          ("model", MODEL), ("pilot_id", PILOT_ID),
                          ("candidate_checkpoint_id", CANDIDATE_CHECKPOINT_ID),
                          ("step49_checkpoint_id", STEP49_CHECKPOINT_ID),
                          ("step49_deployment_id", STEP49_DEPLOYMENT_ID),
                          ("runtime_sha256", EXPECTED_RUNTIME)):
        require(saved.get(key, expected) == expected, f"Gate state changed {key}")
    return saved


def save_state(saved: dict) -> None:
    saved.update(organization=ORG, project_id=PROJECT_ID, model=MODEL,
                 pilot_id=PILOT_ID,
                 candidate_checkpoint_id=CANDIDATE_CHECKPOINT_ID,
                 step49_checkpoint_id=STEP49_CHECKPOINT_ID,
                 step49_deployment_id=STEP49_DEPLOYMENT_ID,
                 runtime_sha256=EXPECTED_RUNTIME)
    _write_json(STATE, saved)


def request_key(stage: str, operation: str, checkpoint_id: str) -> str:
    encoded = f"{ORG}/{PROJECT_ID}/{PILOT_ID}/{checkpoint_id}/{stage}/"
    encoded += f"{EXPECTED_RUNTIME[stage]}/{operation}"
    return str(uuid5(NAMESPACE_URL, encoded))


def local_runtime(stage: str) -> str:
    require(stage in SPEC_NAME, "Unknown game gate stage")
    with tempfile.TemporaryDirectory(prefix=f"pool-v17-{stage}-plan-") as folder:
        digest = runtime_digest(stage_runtime(folder, stage=stage))
    require(digest == EXPECTED_RUNTIME[stage],
            f"Frozen {stage} runtime changed: {digest}")
    require(len(build_spec(stage).tasks) == len(game_identities(stage)),
            "Game gate task count changed")
    return digest


def plan() -> dict:
    audited_prior = audit_prior_openings()
    return {"organization": ORG, "project_id": PROJECT_ID, "model": MODEL,
            "pilot_id": PILOT_ID,
            "candidate_checkpoint_id": CANDIDATE_CHECKPOINT_ID,
            "source_checkpoint_id": STEP49_CHECKPOINT_ID,
            "fixed_live_deployment_id": STEP49_DEPLOYMENT_ID,
            "runtime_sha256": {stage: local_runtime(stage) for stage in SPEC_NAME},
            "games": {stage: len(game_identities(stage)) for stage in SPEC_NAME},
            "options": {stage: evaluation_options(stage) for stage in SPEC_NAME},
            "stage_caps_credits":
                {key: str(value) for key, value in STAGE_CAPS.items()},
            "total_gate_cap_credits": str(GATE_CAP),
            "fresh_wallet_floor_credits": str(budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS),
            "requires_v16_two_stable_pilot_and_first_gate_bill_snapshots": True,
            "requires_checked_wallet_each_paid_command": True,
            "bounded_snapshot_max_age_seconds": 7200,
            "requires_explicit_paid_flag": True,
            "candidate_prompt": "prompt-v14", "fixed_prompt": "league-v4",
            "shot_controls": "v3_full_control", "physics": "guarded_playable_pooltool",
            "prior_openings_checked": audited_prior,
            "no_cloud_resource_created": True}


def checked_candidate(client, saved: dict, checkpoint_id: str) -> dict:
    """Pin only the completed optimizer-updated step-10 pilot weights."""
    require(checkpoint_id == CANDIDATE_CHECKPOINT_ID,
            "v17 can only compare the predeclared pilot step-10 checkpoint")
    identity = checked_pilot_candidate(client, saved, checkpoint_id)
    require(identity["candidate_step"] == 10 and
            identity["candidate_training_id"] == PILOT_ID,
            "v17 candidate must be the pinned v4 pilot optimizer step 10")
    run = client.rl.runs.retrieve(PILOT_ID)
    require(run.training_run_id == PILOT_ID and run.status == "succeeded",
            "Pinned v4 pilot must have succeeded")
    progress = client.rl.runs.progress(PILOT_ID)
    require(progress.completed_steps == 10 and progress.total_steps == 10,
            "Pinned v4 pilot must have all ten optimizer updates")
    require(saved.get("candidate_checkpoint_id", checkpoint_id) == checkpoint_id and
            saved.get("candidate_step", 10) == 10,
            "Game gate is already pinned to another candidate")
    return identity


def checked_cloud(client, saved: dict) -> dict:
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    verify_deployment(client, PROJECT_ID)
    source_checkpoint(client, PROJECT_ID)
    require(saved.get("candidate_checkpoint_id") == CANDIDATE_CHECKPOINT_ID and
            saved.get("step49_deployment_id", STEP49_DEPLOYMENT_ID) ==
            STEP49_DEPLOYMENT_ID, "Select the exact candidate and live fixed policy")
    identity = checked_candidate(client, saved, saved["candidate_checkpoint_id"])
    for key, value in identity.items():
        require(saved.get(key, value) == value, f"Candidate binding changed {key}")
    return identity


def projection(stage: str, dev_bill: object | None = None) -> Decimal:
    if stage == "upload-dev" or stage == "upload-confirm":
        return STAGE_CAPS[stage]
    per_game = HISTORICAL_200_GAME_CREDITS / 200
    if dev_bill is not None:
        per_game = max(per_game, amount(dev_bill) / len(game_identities("dev")))
    count = len(DIAGNOSTICS) if stage == "diagnostic" else len(game_identities(
        "dev" if stage == "submit-dev" else "confirm"))
    return PRICE_MULTIPLIER * (per_game + FROZEN_DEPLOYMENT_PER_GAME_PAD) * count


def reconciled_prior_bills(client) -> tuple[Decimal, Decimal]:
    """Reuse v16's completed pilot and first-gate snapshots and live audit."""
    return budget_v16.reconciled_pilot_bill(client, budget_v16.read_state())


def posted_gate_bills(client, saved: dict) -> tuple[dict[str, Decimal], dict]:
    """Fail closed if an already posted v17 stage crossed its planning cap."""
    _total, by_run = posted_costs(client)
    ids = {
        "diagnostic": [row.get("diagnostic_id") for row in
                       saved.get("diagnostics", {}).values()],
        "upload-dev": [saved.get("specs", {}).get("dev", {}).get(key)
                       for key in ("operation_id", "bench_id")],
        "submit-dev": [saved.get("evals", {}).get("dev", {}).get("eval_id")],
        "upload-confirm": [saved.get("specs", {}).get("confirm", {}).get(key)
                           for key in ("operation_id", "bench_id")],
        "submit-confirm": [saved.get("evals", {}).get("confirm", {}).get("eval_id")],
    }
    billed = {stage: sum((amount(by_run.get(resource_id, 0)) for resource_id
                          in resource_ids if resource_id), Decimal(0))
              for stage, resource_ids in ids.items()}
    for stage, value in billed.items():
        require(value <= STAGE_CAPS[stage],
                f"Posted v17 {stage} bill {value} exceeds its {STAGE_CAPS[stage]}-credit cap")
    require(sum(billed.values(), Decimal(0)) <= GATE_CAP,
            "Posted v17 bill exceeds the full 66-credit cap")
    return billed, by_run


def budget_quote(wallet_balance: object, wallet_checked_at: str | None,
                 *, client, stage: str, first_gate_posted_bill: Decimal,
                 pilot_training_posted_bill: Decimal,
                 posted_bills: dict[str, Decimal],
                 dev_bill: object | None = None,
                 now: datetime | None = None) -> dict:
    require(stage in STAGE_CAPS, "Unknown paid gate stage")
    wallet, wallet_mode, ledger_drift = checked_protected_wallet(
        client, wallet_balance, wallet_checked_at,
        first_gate_posted_bill=first_gate_posted_bill,
        pilot_training_posted_bill=pilot_training_posted_bill,
        protected_floor=budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS,
        now=now)
    projected = projection(stage, dev_bill)
    require(projected <= STAGE_CAPS[stage],
            f"{stage} projection exceeds its preallocated stage cap")
    require(sum(STAGE_CAPS.values(), Decimal(0)) == GATE_CAP,
            "v17 stage cap sum changed")
    return {"wallet_balance_credits": str(wallet),
            "wallet_checked_at": wallet_checked_at, "wallet_mode": wallet_mode,
            "snapshot_posted_ledger_drift_credits": str(ledger_drift),
            "fresh_wallet_floor_credits":
                str(budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS),
            "pilot_training_posted_bill_credits":
                str(pilot_training_posted_bill),
            "first_gate_posted_bill_credits": str(first_gate_posted_bill),
            "first_gate_bill_already_net_of_wallet": True,
            "stage": stage, "stage_projection_credits": str(projected),
            "stage_cap_credits": str(STAGE_CAPS[stage]),
            "posted_v17_stage_bills_credits":
                {key: str(value) for key, value in posted_bills.items()},
            "development_bill_posted": dev_bill is not None,
            "historical_projection_used": stage == "submit-confirm" and dev_bill is None,
            "total_gate_cap_credits": str(GATE_CAP),
            "other_v16_gate_reserved_credits": str(budget_v16.NEW_GATE_CAP),
            "historical_200_game_reference_credits":
                str(HISTORICAL_200_GAME_CREDITS),
            "provider_dollar_or_rollout_autostop": False}


def uploaded_spec(client, saved: dict, stage: str) -> tuple[str, str]:
    record = saved.get("specs", {}).get(stage, {})
    bench_id = record.get("bench_id")
    require(bench_id, f"Upload the {stage} spec first")
    spec = client.specs.retrieve(bench_id)
    ready = client.specs.retrieve_readiness(bench_id)
    require(spec.agent_id == PROJECT_ID and spec.name == SPEC_NAME[stage] and
            ready.ready, f"{stage} spec is not the exact ready project spec")
    _mapping, cloud_hash = task_map(client, bench_id, stage)
    require(record.get("cloud_runtime_content_hash") == cloud_hash and
            record.get("runtime_sha256") == EXPECTED_RUNTIME[stage],
            f"{stage} runtime differs from pinned upload")
    return bench_id, cloud_hash


def verify_existing_eval(client, saved: dict, stage: str) -> None:
    record = saved.get("evals", {}).get(stage, {})
    require(record.get("eval_id") and
            record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
            "Existing evaluation has no pinned candidate")
    run = client.evals.runs.retrieve(record["eval_id"])
    require(run.agent_id == PROJECT_ID and
            run.bench_id == saved["specs"][stage]["bench_id"] and
            run.base_model_slug == MODEL and
            run.parent_checkpoint_id == saved["candidate_checkpoint_id"] and
            run.training_run_id == PILOT_ID and
            run.deployment_id is None and run.options is not None and
            all(getattr(run.options, key, None) == value
                for key, value in evaluation_options(stage).items()),
            "Existing evaluation differs from the pinned checkpoint request")


def diagnostic_audit(client, diagnostic_id: str, case: str) -> dict:
    status = client.diagnostics.get_status(diagnostic_id)
    require(status.status == "completed", f"Diagnostic {case} is not complete")
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    require(not report.failure and report.base_model_slug == MODEL and
            len(report.tasks or []) == 1, f"Diagnostic {case} failed")
    item = report.tasks[0]
    require(item.status == "completed" and
            item.termination_reason == "ENV_DONE" and
            item.reward in (0.0, 0.5, 1.0) and not item.failure and
            item.trajectory_id, f"Diagnostic {case} lacks a native game")
    row = audit_case(client, item, DIAGNOSTICS[case], "dev")
    require(row["shots"] > 0, f"Diagnostic {case} played no physical shot")
    return {"diagnostic_id": diagnostic_id, "case": case,
            "trajectory_id": item.trajectory_id, "outcome": row["outcome"],
            "shots": row["shots"]}


def require_diagnostics(client, saved: dict) -> list[dict]:
    records = saved.get("diagnostics", {})
    require(set(records) == set(DIAGNOSTICS),
            "Four dev diagnostics are required")
    return [diagnostic_audit(client, records[case].get("diagnostic_id"), case)
            for case in DIAGNOSTICS]


def audited_dev(client, saved: dict) -> dict:
    bench_id, cloud_hash = uploaded_spec(client, saved, "dev")
    record = saved.get("evals", {}).get("dev", {})
    run_id = record.get("eval_id")
    require(run_id, "Submit the development evaluation first")
    report = read_run(client, bench_id, run_id, stage="dev",
                      candidate_checkpoint_id=saved["candidate_checkpoint_id"],
                      expected_runtime_hash=cloud_hash)
    require(record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
            "Development evaluation used another checkpoint")
    summary = report["promotion"]
    # Sixteen games are a wiring/price screen, too small for a skill decision.
    # read_run already fails closed on any missing/failed/changed native game.
    passed = report["native_env_done"] == 16 and report["failed_rollouts"] == 0
    report["development_screen"] = {"passed": bool(passed),
                                     "criteria": "16/16 native games physically replayed; no failed rollout",
                                     "candidate_score_diagnostic_only":
                                         summary["candidate_score"]}
    return report


def require_dev_pass(client, saved: dict) -> dict:
    record = saved.get("reports", {}).get("dev", {})
    path = REPORT["dev"]
    require(path.is_file() and record.get("sha256") == _sha(path.read_bytes()),
            "Pinned native development report is missing or changed")
    fresh = audited_dev(client, saved)
    # Physical game rows contain tuples (groups and pocket events); the saved
    # JSON report necessarily stores these as arrays.
    normalized = json.loads(json.dumps(fresh))
    require(json.loads(path.read_text()) == normalized and
            fresh["development_screen"]["passed"],
            "Development native replay failed its screen")
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "status", "select",
                                            "reconcile-prior", "diagnose",
                                            "audit-diagnostics", "upload-dev",
                                            "submit-dev", "report-dev",
                                            "upload-confirm", "submit-confirm",
                                            "report-confirm"))
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--case", choices=tuple(DIAGNOSTICS))
    parser.add_argument("--wallet-balance")
    parser.add_argument("--wallet-checked-at",
                        help="Provider wallet timestamp in ISO8601 UTC; only the pinned 03:25 quote can use the bounded snapshot guard")
    parser.add_argument("--paid", action="store_true",
                        help="Required for explicit paid diagnostics, uploads, and evaluations")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read_state(), indent=2))
        return
    if args.command == "reconcile-prior":
        with budget_v16.locked_state():
            prior = budget_v16.read_state()
            client = checked_client()
            observation = budget_v16.pilot_bill_snapshot(client)
            outcome = budget_v16.record_pilot_bill(prior, observation)
            budget_v16.save_state(prior)
        print(json.dumps({**outcome, "observation": observation,
                          "no_cloud_resource_created": True}, indent=2))
        return
    paid_stage = {"diagnose": "diagnostic", **{key: key for key in STAGE_CAPS
                                              if key != "diagnostic"}}
    paid_commands = set(paid_stage)
    if args.command == "select":
        require(args.checkpoint_id == CANDIDATE_CHECKPOINT_ID,
                "select requires the exact pinned pilot step-10 --checkpoint-id")
    if args.command in paid_commands:
        require(args.paid, "Paid commands require the explicit --paid flag")
        require(args.wallet_balance is not None and args.wallet_checked_at,
                "Paid commands require a fresh provider wallet balance and timestamp")
    stage = "confirm" if "confirm" in args.command else "dev"
    local_runtime(stage)
    audit_prior_openings()
    with locked_state():
        saved = read_state()
        client = checked_client()
        links = PlatformLinks(ORG)
        if args.command == "select":
            verify_deployment(client, PROJECT_ID)
            source_checkpoint(client, PROJECT_ID)
            saved.update(checked_candidate(client, saved, args.checkpoint_id))
            save_state(saved)
            print(json.dumps({"candidate_checkpoint_id": saved["candidate_checkpoint_id"],
                              "candidate_step": saved["candidate_step"],
                              "training_url": links.training(PILOT_ID),
                              "no_cloud_resource_created": True}, indent=2))
            return
        checked_cloud(client, saved)
        if args.command == "audit-diagnostics":
            print(json.dumps(require_diagnostics(client, saved), indent=2))
            return
        if args.command in {"report-dev", "report-confirm"}:
            if stage == "dev":
                report = audited_dev(client, saved)
            else:
                require_dev_pass(client, saved)
                bench_id, cloud_hash = uploaded_spec(client, saved, "confirm")
                record = saved.get("evals", {}).get("confirm", {})
                require(record.get("eval_id") and
                        record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
                        "Confirmation evaluation is missing or changed")
                report = read_run(client, bench_id, record["eval_id"],
                                  stage="confirm",
                                  candidate_checkpoint_id=saved["candidate_checkpoint_id"],
                                  expected_runtime_hash=cloud_hash)
            report_sha = _write_json(REPORT[stage], report)
            saved.setdefault("reports", {})[stage] = {
                "sha256": report_sha, "eval_id": report["run_id"],
                "checkpoint_id": saved["candidate_checkpoint_id"]}
            save_state(saved)
            print(json.dumps({"report": str(REPORT[stage]),
                              "promotion": report["promotion"],
                              "development_screen": report.get("development_screen")},
                             indent=2))
            return
        require(args.command in paid_commands, "Unknown cloud command")
        first_gate_bill, pilot_training_bill = reconciled_prior_bills(client)
        posted_bills, by_run = posted_gate_bills(client, saved)
        dev_bill = None
        if stage == "confirm":
            require_dev_pass(client, saved)
            dev_id = saved["evals"]["dev"]["eval_id"]
            if amount(by_run.get(dev_id, 0)) > 0:
                dev_bill = by_run[dev_id]
            # A completed, strictly replayed development evaluation can be
            # followed by confirmation before asynchronous billing posts. In
            # that case projection() uses the padded historical 200-game cost;
            # the full v17 stage allowance remains reserved either way.
        cost = budget_quote(args.wallet_balance, args.wallet_checked_at,
                            client=client, stage=paid_stage[args.command],
                            first_gate_posted_bill=first_gate_bill,
                            pilot_training_posted_bill=pilot_training_bill,
                            posted_bills=posted_bills, dev_bill=dev_bill)
        if args.command == "diagnose":
            require(args.case, "diagnose requires --case")
            record = saved.setdefault("diagnostics", {}).setdefault(args.case, {})
            if not record.get("diagnostic_id"):
                require(not record.get("submitted"),
                        "Unkeyed diagnostic receipt is ambiguous; inspect before retry")
                record["submitted"] = True
                save_state(saved)
                with tempfile.TemporaryDirectory(prefix="pool-v17-diagnostic-") as folder:
                    root = stage_runtime(folder, stage="dev")
                    require(runtime_digest(root) == EXPECTED_RUNTIME["dev"],
                            "Diagnostic package changed")
                    task = task_spec("dev", *DIAGNOSTICS[args.case]).model_copy(
                        update={"runtime": DockerfileBuild("Dockerfile")})
                    checked_protected_wallet(
                        client, args.wallet_balance, args.wallet_checked_at,
                        first_gate_posted_bill=first_gate_bill,
                        pilot_training_posted_bill=pilot_training_bill,
                        protected_floor=budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS)
                    receipt = start_task_diagnostic(
                        client, task, agent_id=PROJECT_ID, root=root,
                        base_model_slug=MODEL,
                        options={key: value for key, value in OPTIONS.items()
                                 if not key.startswith("val_")})
                record["diagnostic_id"] = receipt.benchmark_diagnostic_id
                save_state(saved)
            print(json.dumps({"diagnostic_id": record["diagnostic_id"],
                              "case": args.case, "budget": cost}, indent=2))
            return
        if args.command.startswith("upload-"):
            if stage == "dev":
                require_diagnostics(client, saved)
            record = saved.setdefault("specs", {}).setdefault(stage, {})
            if not record.get("bench_id"):
                with tempfile.TemporaryDirectory(prefix=f"pool-v17-{stage}-upload-") as folder:
                    root = stage_runtime(folder, stage=stage)
                    require(runtime_digest(root) == EXPECTED_RUNTIME[stage],
                            "Upload package changed")
                    if record.get("operation_id"):
                        operation = get_operation(client, record["operation_id"])
                    else:
                        checked_protected_wallet(
                            client, args.wallet_balance, args.wallet_checked_at,
                            first_gate_posted_bill=first_gate_bill,
                            pilot_training_posted_bill=pilot_training_bill,
                            protected_floor=budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS)
                        operation = start_push(
                            client, build_spec(stage), agent_id=PROJECT_ID,
                            root=root, build_images=True,
                            idempotency_key=request_key(
                                stage, "upload", saved["candidate_checkpoint_id"]))
                        record["operation_id"] = operation.id
                        save_state(saved)
                    result = operation.result(timeout=45 * 60)
                    record["bench_id"] = result.status.bench_id
                    record["runtime_sha256"] = EXPECTED_RUNTIME[stage]
                    save_state(saved)
            # Verify all remote tasks and pin this stage's own cloud hash.
            mapping, cloud_hash = task_map(client, record["bench_id"], stage)
            spec = client.specs.retrieve(record["bench_id"])
            require(spec.agent_id == PROJECT_ID and
                    client.specs.retrieve_readiness(record["bench_id"]).ready and
                    len(mapping) == len(game_identities(stage)) and
                    record.get("cloud_runtime_content_hash", cloud_hash) == cloud_hash,
                    "Uploaded spec is incomplete or changed")
            record["cloud_runtime_content_hash"] = cloud_hash
            save_state(saved)
            print(json.dumps({"bench_id": record["bench_id"],
                              "url": links.spec(PROJECT_ID, record["bench_id"]),
                              "runtime_sha256": EXPECTED_RUNTIME[stage],
                              "cloud_runtime_content_hash": cloud_hash,
                              "budget": cost}, indent=2))
            return
        if args.command.startswith("submit-"):
            if stage == "dev":
                require_diagnostics(client, saved)
            bench_id, _cloud_hash = uploaded_spec(client, saved, stage)
            record = saved.setdefault("evals", {}).setdefault(stage, {})
            if not record.get("eval_id"):
                checked_protected_wallet(
                    client, args.wallet_balance, args.wallet_checked_at,
                    first_gate_posted_bill=first_gate_bill,
                    pilot_training_posted_bill=pilot_training_bill,
                    protected_floor=budget_v16.RECONCILED_WALLET_FLOOR + V18_COLLECTION_HOLDS)
                receipt = client.evals.create(
                    bench_id=bench_id, base_model_slug=MODEL,
                    parent_checkpoint_id=saved["candidate_checkpoint_id"],
                    task_split="test", options=evaluation_options(stage),
                    display_name=f"V17 live-protocol pilot {stage} step10 vs live step49",
                    idempotency_key=request_key(
                        stage, f"eval/{bench_id}/{json.dumps(evaluation_options(stage), sort_keys=True)}",
                        saved["candidate_checkpoint_id"]))
                record["eval_id"] = receipt.eval_run_id
                record["checkpoint_id"] = saved["candidate_checkpoint_id"]
                save_state(saved)
            require(record.get("checkpoint_id") == saved["candidate_checkpoint_id"],
                    "Existing evaluation used another checkpoint")
            if record.get("eval_id") and record.get("verified_before"):
                verify_existing_eval(client, saved, stage)
            else:
                # The initial create receipt is authoritative; API run details
                # can appear a moment later. Every repeat verifies them first.
                record["verified_before"] = True
                save_state(saved)
            print(json.dumps({"eval_id": record["eval_id"],
                              "url": links.evaluation(record["eval_id"]),
                              "budget": cost}, indent=2))
            return
        raise AssertionError("Unknown command")


if __name__ == "__main__":
    main()
