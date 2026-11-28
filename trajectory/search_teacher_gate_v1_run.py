"""Stage and audit a paired full-game gate for step-49 Qwen versus guarded search.

``check`` is strictly local. ``diagnose`` starts four one-game managed smoke
tasks, ``upload`` registers the frozen 200-game test spec, and ``submit`` starts
the checkpoint evaluation. These cloud actions are deliberately separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import BenchmarkSpec, Client, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks

from search_teacher_gate_v1.openings import (BREAK_BASE, KINDS, POST_BASE,
                                             RACKS_PER_KIND, audit_prior_openings,
                                             identities, verify_openings)
from search_teacher_gate_v1.packaging import stage_runtime
from search_teacher_gate_v1.report import summarize_matches


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "search_teacher_gate_v1_runtime"
STATE = ROOT / ".trajectory-search-teacher-gate-v1-state.json"
REPORT = ROOT / "search_teacher_gate_v1_report.json"
ORG_KEY = "sf-hackathon"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
QWEN_MODEL = "Qwen/Qwen3.6-35B-A3B"
CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
TRAINING_RUN_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
SPEC_NAME = "eight-ball-v1-guarded-search-teacher-vs-step49-qwen"
GAME_COUNT = RACKS_PER_KIND * len(KINDS) * 2
TASK_LABEL = re.compile(r"teacher-(post|break)-seed-(\d{10})-qwen-seat-([01])")
FROZEN_SHA256 = "21b5733f28aab5b8c966273913c471beb201eab231b99a664aadc63a856dbd24"
OPTIONS = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 81920,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 7200,
    "val_max_concurrent_trajectories": 8,
}
DIAGNOSTICS = (("post", POST_BASE, 0), ("post", POST_BASE, 1),
               ("break", BREAK_BASE, 0), ("break", BREAK_BASE, 1))
CREDIT_CEILING_USD = 1000.0
RESERVE_USD = 325.0
HISTORICAL_200_GAME_USD = 17.37907528
HISTORICAL_200_GAME_EVAL_IDS = (
    "evr_082271bc6c314fe5b2514f7d063398e5",
    "evr_f21c9e275bdb42fb90af3ebe0820e2b7",
)
COST_MARGIN = 3.0


def runtime_digest() -> str:
    hashes = {path.relative_to(RUNTIME).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in RUNTIME.rglob("*") if path.is_file() and path.suffix != ".pyc"}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def prepare_runtime() -> str:
    verify_openings()
    audit_prior_openings()
    if not RUNTIME.exists():
        stage_runtime(RUNTIME)
    expected = {
        "search_teacher_gate_v1/harness.py", "search_teacher_gate_v1/openings.py",
        "search_teacher_gate_v1/post_break.jsonl",
        "search_teacher_gate_v1/varied_break.jsonl",
        "search_teacher_gate_v1/__init__.py", "decision_v10/opponent.py",
        "decision_v10/__init__.py", "Dockerfile", ".dockerignore",
    }
    for name in expected:
        source = ROOT / name if name not in ("Dockerfile", ".dockerignore") else \
            ROOT / "search_teacher_gate_v1" / name
        if not (RUNTIME / name).is_file() or (RUNTIME / name).read_bytes() != source.read_bytes():
            raise RuntimeError(f"Staged teacher gate differs from source: {name}")
    actual = {path.relative_to(RUNTIME).as_posix() for path in RUNTIME.rglob("*")
              if path.is_file() and path.suffix != ".pyc"}
    if any(name.endswith(".tmp") for name in actual):
        raise RuntimeError("Teacher gate runtime contains a temporary file")
    digest = runtime_digest()
    if FROZEN_SHA256 and digest != FROZEN_SHA256:
        raise RuntimeError(f"Frozen teacher gate changed: {digest} != {FROZEN_SHA256}")
    return digest


def task(kind: str, seed: int, seat: int, *, with_runtime: bool = False) -> TaskSpec:
    if (kind, seed) not in verify_openings() or seat not in (0, 1) or isinstance(seat, bool):
        raise ValueError("Task is outside the 100 frozen racks and two seats")
    kwargs = dict(
        name=f"teacher-{kind}-seed-{seed}-qwen-seat-{seat}",
        split="test",
        run_command=("python -u -m search_teacher_gate_v1.harness "
                     f"--kind {kind} --seed {seed} --qwen-seat {seat}"),
        env_vars={},
        tags=["8-ball", "paired-full-game", "search-teacher-24",
              "guarded-physics-v8", "league-v4-observation",
              "full-v3-shot-controls", "step49-qwen"],
    )
    if with_runtime:
        kwargs["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**kwargs)


def key(suffix: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ORG_KEY}/{SPEC_NAME}/{FROZEN_SHA256}/"
                                f"{CHECKPOINT_ID}/{suffix}"))


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def write_state(value: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, STATE)


def require_organization(client: Client) -> None:
    org = client.organizations.retrieve_current()
    if org["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {org}")


def budget_gate(client: Client, saved: dict) -> dict:
    """Conservatively project this eval against posted organization charges."""
    items = []
    offset = 0
    while True:
        page = client.billing.list_run_costs(limit=50, offset=offset)
        items.extend(page.items)
        if len(items) >= page.total or not page.items:
            break
        offset += len(page.items)
    posted = sum(item.cents / 100 for item in items)
    by_id = {item.run_id: item.cents / 100 for item in items}
    diagnostic_ids = [record["id"] for record in saved.get("diagnostics", {}).values()
                      if record.get("id")]
    diagnostic_costs = {did: by_id[did] for did in diagnostic_ids if by_id.get(did, 0) > 0}
    historical_posted_now = sum(by_id.get(run_id, 0.0)
                                for run_id in HISTORICAL_200_GAME_EVAL_IDS)
    historical_reference = max(HISTORICAL_200_GAME_USD, historical_posted_now)
    historical_projection = historical_reference * COST_MARGIN
    diagnostic_projection = (max(diagnostic_costs.values()) * GAME_COUNT * COST_MARGIN
                             if diagnostic_costs else 0.0)
    projection = max(historical_projection, diagnostic_projection)
    result = {
        "posted_organization_usd": round(posted, 2),
        "historical_200_game_reference_usd": round(historical_reference, 4),
        "historical_reference_eval_ids": list(HISTORICAL_200_GAME_EVAL_IDS),
        "posted_diagnostic_games": len(diagnostic_costs),
        "diagnostic_billing_status":
            "reported" if diagnostic_costs else "unavailable_in_run_costs",
        "largest_posted_diagnostic_usd":
            round(max(diagnostic_costs.values()), 4) if diagnostic_costs else None,
        "projected_eval_usd_with_3x_margin": round(projection, 2),
        "reserve_usd": RESERVE_USD,
        "credit_ceiling_usd": CREDIT_CEILING_USD,
        "unposted_costs_included": False,
        "passes": posted + projection + RESERVE_USD <= CREDIT_CEILING_USD,
    }
    if not result["passes"]:
        raise RuntimeError(f"Teacher gate budget failed: {json.dumps(result)}")
    return result


def _diagnostic_key(kind: str, seat: int) -> str:
    return f"{kind}-{seat}"


def verify_diagnostics(client: Client, diagnostics: dict) -> None:
    required = {_diagnostic_key(kind, seat) for kind, _, seat in DIAGNOSTICS}
    if set(diagnostics) != required:
        raise RuntimeError("All four opening/seat diagnostics are required")
    openings = verify_openings()
    for kind, seed, seat in DIAGNOSTICS:
        label = _diagnostic_key(kind, seat)
        record = diagnostics[label]
        did = record.get("id")
        if not did or client.diagnostics.get_status(did).status != "completed":
            raise RuntimeError(f"Diagnostic {label} is not completed")
        report = client.diagnostics.get_diagnostics(did)
        if report.failure or report.base_model_slug != QWEN_MODEL or len(report.tasks or []) != 1:
            raise RuntimeError(f"Diagnostic {label} has no clean Qwen task")
        result = report.tasks[0]
        if (result.status != "completed" or result.termination_reason != "ENV_DONE" or
                result.reward not in (0.0, 0.5, 1.0) or result.failure or
                not result.trajectory_id):
            raise RuntimeError(f"Diagnostic {label} failed native grading: {result}")
        trajectory = client.trajectories.retrieve(result.trajectory_id,
                                                  include_reward_components=True)
        components = [part for part in trajectory.reward_components or []
                      if part.name == "search_teacher_match"]
        if (trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != result.task_id or trajectory.reward != result.reward or
                len(components) != 1 or components[0].value != result.reward or
                not components[0].explanation):
            raise RuntimeError(f"Diagnostic {label} lacks a native match result")
        try:
            summary = json.loads(components[0].explanation)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Diagnostic {label} has malformed summary") from exc
        opening = openings[kind, seed]
        if (summary.get("kind"), summary.get("seed"), summary.get("qwen_seat")) != \
                (kind, seed, seat) or summary.get("opening_sha256") != opening["state_sha256"] or \
                summary.get("geometry_sha256") != opening["geometry_sha256"] or \
                summary.get("search_simulations") != 24 or \
                (summary.get("winner") is None and result.reward != 0.5) or \
                (summary.get("winner") is not None and
                 result.reward != float(summary["winner"] == seat)):
            raise RuntimeError(f"Diagnostic {label} used the wrong opening or grade")


def verify_spec(client: Client, bench_id: str) -> tuple[dict[str, tuple[str, int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAME or list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise RuntimeError("Wrong teacher gate or unexpected train tasks")
    expected = {(kind, seed, seat) for kind, seed in identities() for seat in (0, 1)}
    mapping: dict[str, tuple[str, int, int]] = {}
    seen: set[tuple[str, int, int]] = set()
    runtimes: set[str] = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        match = TASK_LABEL.fullmatch(item.label or "")
        if not match:
            raise RuntimeError(f"Unexpected teacher task {item.label!r}")
        identity = match[1], int(match[2]), int(match[3])
        if (identity not in expected or identity in seen or not item.task_id or
                item.task_id in mapping or item.split != "test" or
                not item.runtime_id or item.run_command !=
                task(*identity).run_command):
            raise RuntimeError(f"Wrong teacher game identity {item.label!r}")
        seen.add(identity)
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    if seen != expected or len(tasks) != GAME_COUNT or len(runtimes) != 1:
        raise RuntimeError("Teacher gate lacks exactly 200 paired games on one runtime")
    runtime_id = next(iter(runtimes))
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id == runtime_id]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("Teacher gate has no verifiable runtime content hash")
    return mapping, runtime[0].content_hash


def report_eval(client: Client, bench_id: str, run_id: str) -> dict:
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != QWEN_MODEL or
            run.parent_checkpoint_id != CHECKPOINT_ID or
            run.deployment_id is not None or run.training_run_id != TRAINING_RUN_ID or
            selection is None or selection.split != "test" or
            selection.available_task_count != GAME_COUNT or
            selection.selected_task_count != GAME_COUNT or
            run.total_rollouts != GAME_COUNT):
        raise RuntimeError("Evaluation is not the complete frozen step-49 teacher match")
    if run.options is None or {name: getattr(run.options, name, None) for name in OPTIONS} != OPTIONS:
        raise RuntimeError("Teacher match inference settings differ from the frozen spec")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != GAME_COUNT or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Teacher match lacks 200 clean native game grades")
    task_ids, runtime_hash = verify_spec(client, bench_id)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if len(rewards) != GAME_COUNT:
        raise RuntimeError("Teacher match lacks 200 native reward rows")
    seen_tasks: set[str] = set()
    seen_trajectories: set[str] = set()
    rows: list[tuple[float, dict]] = []
    for item in rewards:
        if (item.task_id not in task_ids or item.task_id in seen_tasks or
                not item.trajectory_id or item.trajectory_id in seen_trajectories or
                type(item.reward) not in (int, float) or
                not math.isfinite(item.reward) or item.reward not in (0.0, 0.5, 1.0)):
            raise RuntimeError("Unexpected or repeated native teacher reward")
        seen_tasks.add(item.task_id)
        seen_trajectories.add(item.trajectory_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        if (trajectory.status != "completed" or trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != item.task_id or trajectory.reward != item.reward):
            raise RuntimeError(f"Trajectory {item.trajectory_id} has no native game outcome")
        components = [part for part in trajectory.reward_components or []
                      if part.name == "search_teacher_match"]
        if (len(components) != 1 or not components[0].explanation or
                components[0].value != item.reward):
            raise RuntimeError(f"Trajectory {item.trajectory_id} lacks native match grade")
        try:
            summary = json.loads(components[0].explanation)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Trajectory {item.trajectory_id} has malformed game summary") from exc
        if (summary.get("kind"), summary.get("seed"), summary.get("qwen_seat")) != task_ids[item.task_id]:
            raise RuntimeError(f"Trajectory {item.trajectory_id} differs from its task")
        rows.append((item.reward, summary))
    details = summarize_matches(rows)
    qwen_mean = 1 - details["search_match_score"]
    if (run.reward_mean is None or not math.isfinite(run.reward_mean) or
            abs(run.reward_mean - qwen_mean) > 0.0001):
        raise RuntimeError("Native evaluation mean and game grade disagree")
    return {"eval_id": run_id, "bench_id": bench_id,
            "runtime_content_hash": runtime_hash, "runtime_sha256": FROZEN_SHA256,
            "qwen_checkpoint_id": CHECKPOINT_ID, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "diagnose", "upload", "budget",
                                            "submit", "status", "report"))
    args = parser.parse_args()
    digest = prepare_runtime()
    if args.command == "check":
        print(json.dumps({"spec": SPEC_NAME, "runtime_sha256": digest,
                          "racks": len(identities()), "games": GAME_COUNT,
                          "post_seeds": [POST_BASE, POST_BASE + RACKS_PER_KIND - 1],
                          "break_seeds": [BREAK_BASE, BREAK_BASE + RACKS_PER_KIND - 1],
                          "model": QWEN_MODEL, "checkpoint": CHECKPOINT_ID,
                          "search_simulations_per_shot": 24,
                          "prior_states_checked": audit_prior_openings(),
                          "options": OPTIONS}, indent=2))
        return
    saved = read_state()
    if saved and saved.get("runtime_sha256") != digest:
        raise RuntimeError("Saved teacher gate state belongs to another runtime")
    saved.setdefault("runtime_sha256", digest)
    saved.setdefault("checkpoint_id", CHECKPOINT_ID)
    if saved["checkpoint_id"] != CHECKPOINT_ID:
        raise RuntimeError("Saved teacher gate state belongs to another checkpoint")
    client = Client()
    require_organization(client)
    links = PlatformLinks.from_client(client)
    if args.command == "diagnose":
        records = saved.setdefault("diagnostics", {})
        for kind, seed, seat in DIAGNOSTICS:
            label = _diagnostic_key(kind, seat)
            record = records.setdefault(label, {})
            if not record.get("id"):
                if record.get("submitted"):
                    raise RuntimeError(f"Diagnostic {label} receipt may be lost; inspect Trajectory")
                record["submitted"] = True
                write_state(saved)
                receipt = start_task_diagnostic(
                    client, task(kind, seed, seat, with_runtime=True),
                    agent_id=PROJECT_ID, root=RUNTIME, base_model_slug=QWEN_MODEL,
                    options={name: value for name, value in OPTIONS.items()
                             if not name.startswith("val_")},
                )
                record["id"] = receipt.benchmark_diagnostic_id
                write_state(saved)
            print("Diagnostic", label, record["id"], flush=True)
        return
    if args.command == "upload":
        verify_diagnostics(client, saved.get("diagnostics", {}))
        if not saved.get("bench_id"):
            spec = BenchmarkSpec(
                name=SPEC_NAME,
                description=("200 full-game paired 8-ball matches on 100 fresh racks: "
                             "50 post-break and 50 varied-break openings, both Qwen seats. "
                             "Step-49 Qwen uses the league-v4 observation and unrestricted "
                             "v3 angle, power, spin, elevation, placement, and calls; a "
                             "fixed 24-simulation search plays the other seat. Native "
                             "guarded Game.play transitions decide every outcome."),
                runtime=DockerfileBuild("Dockerfile"),
                tasks=[task(kind, seed, seat) for kind, seed in identities()
                       for seat in (0, 1)],
            )
            receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME,
                           build_images=True, idempotency_key=key("upload"))
            saved["bench_id"] = receipt.bench_id
            write_state(saved)
        bench_id = saved["bench_id"]
        if not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError(f"Teacher gate {bench_id} is not ready")
        _, runtime_hash = verify_spec(client, bench_id)
        if saved.get("cloud_runtime_content_hash") not in (None, runtime_hash):
            raise RuntimeError("Uploaded teacher gate runtime content hash changed")
        saved["cloud_runtime_content_hash"] = runtime_hash
        write_state(saved)
        print("Teacher gate spec:", bench_id, links.spec(PROJECT_ID, bench_id))
        return
    if args.command == "submit":
        verify_diagnostics(client, saved.get("diagnostics", {}))
        bench_id = saved.get("bench_id")
        if not bench_id or not client.specs.retrieve_readiness(bench_id).ready:
            raise RuntimeError("Upload the verified teacher gate spec first")
        _, runtime_hash = verify_spec(client, bench_id)
        if not saved.get("cloud_runtime_content_hash") or \
                saved["cloud_runtime_content_hash"] != runtime_hash:
            raise RuntimeError("Teacher gate cloud runtime differs from uploaded runtime")
        if not saved.get("eval_id"):
            print("Teacher gate budget:", json.dumps(budget_gate(client, saved)), flush=True)
            receipt = client.evals.create(
                bench_id=bench_id, base_model_slug=QWEN_MODEL,
                parent_checkpoint_id=CHECKPOINT_ID, task_split="test",
                options=OPTIONS,
                display_name=f"Step-49 Qwen vs guarded search 24 ({GAME_COUNT} paired games)",
                idempotency_key=key(f"eval/{bench_id}"),
            )
            saved["eval_id"] = receipt.eval_run_id
            write_state(saved)
        print("Teacher gate eval:", saved["eval_id"],
              links.evaluation(saved["eval_id"]))
        return
    if args.command == "budget":
        print(json.dumps(budget_gate(client, saved), indent=2))
        return
    for label, record in saved.get("diagnostics", {}).items():
        if did := record.get("id"):
            print("Diagnostic", label, did, client.diagnostics.get_status(did).status)
        elif record.get("submitted"):
            print("Diagnostic", label, "receipt missing")
    if bench_id := saved.get("bench_id"):
        print("Teacher gate spec:", bench_id, links.spec(PROJECT_ID, bench_id))
    if args.command == "report" and not saved.get("eval_id"):
        raise RuntimeError("No teacher gate evaluation has been submitted")
    if run_id := saved.get("eval_id"):
        run = client.evals.runs.retrieve(run_id)
        progress = client.evals.runs.progress(run_id)
        live = progress.live
        print("Teacher gate eval:", run_id, run.status,
              "scored", live.scored_rollouts if live else None,
              "failed", live.failed_rollouts if live else None,
              "remaining", progress.remaining_rollouts, links.evaluation(run_id))
        if args.command == "report":
            if not saved.get("cloud_runtime_content_hash"):
                raise RuntimeError("Teacher gate has no pinned cloud runtime content hash")
            result = report_eval(client, saved["bench_id"], run_id)
            if result["runtime_content_hash"] != saved["cloud_runtime_content_hash"]:
                raise RuntimeError("Reported teacher gate used another cloud runtime")
            REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
