"""Idempotent Trajectory upload, diagnostics, and paired step-49 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from league_v8_run import MODEL, ORG, PROJECT, verified_checkpoint
from relative_aim_gate.packaging import runtime_digest, stage_runtime
from relative_aim_gate.spec import SPEC_NAMES, TEST_GAMES, VARIANTS, build_spec


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-relative-aim-gate-state.json"
SOURCE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
STEP49_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
OPPONENT_DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
OPTIONS = {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "max_output_tokens_per_turn": 1024,
    "max_output_tokens_per_trajectory": 80 * 1024,
    "max_turns_per_trajectory": 200,
    "trajectory_timeout_seconds": 7200,
}


def digest_now() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-relative-aim-check-") as folder:
        return runtime_digest(stage_runtime(folder))


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(data: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def bound_state(digest: str) -> dict:
    data = read_state()
    if data and data.get("runtime_sha256") != digest:
        raise RuntimeError("Saved gate state belongs to a different runtime")
    if not data:
        data = {"runtime_sha256": digest, "specs": {}, "diagnostics": {}, "evals": {}}
        save_state(data)
    return data


def idempotency_key(request: dict) -> str:
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    return str(uuid5(NAMESPACE_URL, "pool-relative-aim:" + hashlib.sha256(encoded).hexdigest()))


def checked_client() -> Client:
    client = Client()
    current = client.organizations.retrieve_current()["organization_key"]
    if current != ORG:
        raise RuntimeError(f"Expected {ORG}, got {current}")
    return client


def project_id(client: Client) -> str:
    matches = [project for project in client.projects.list(search=PROJECT).items
               if project.name == PROJECT]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {PROJECT} project, found {len(matches)}")
    return matches[0].agent_id


def require_ready_spec(client: Client, data: dict, variant: str) -> str:
    bench_id = data["specs"].get(variant, {}).get("bench_id")
    if not bench_id:
        raise RuntimeError(f"Upload {variant} spec first")
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAMES[variant]:
        raise RuntimeError(f"{bench_id} is not {SPEC_NAMES[variant]}")
    if not client.specs.retrieve_readiness(bench_id).ready:
        raise RuntimeError(f"{bench_id} is not ready")
    return bench_id


def upload(client: Client, project: str, links: PlatformLinks, digest: str,
           *, wait_seconds: int) -> None:
    with tempfile.TemporaryDirectory(prefix="pool-relative-aim-upload-") as folder:
        root = stage_runtime(folder)
        if runtime_digest(root) != digest:
            raise RuntimeError("Runtime changed during staging")
        for variant in VARIANTS:
            data = bound_state(digest)
            record = data["specs"].setdefault(variant, {})
            if record.get("bench_id"):
                bench_id = require_ready_spec(client, data, variant)
                print(variant, "ready spec", bench_id, links.spec(project, bench_id), flush=True)
                continue
            if record.get("operation_id"):
                operation = get_operation(client, record["operation_id"])
            else:
                request = {"kind": "upload", "variant": variant,
                           "runtime_sha256": digest, "opponent": OPPONENT_DEPLOYMENT_ID}
                operation = start_push(
                    client, build_spec(variant, OPPONENT_DEPLOYMENT_ID),
                    agent_id=project, root=root, build_images=True,
                    idempotency_key=idempotency_key(request),
                )
                record["operation_id"] = operation.id
                save_state(data)
                print(variant, "upload operation", operation.id, flush=True)
            try:
                result = operation.result(timeout=wait_seconds)
            except TimeoutError:
                print(variant, "upload pending", operation.id, flush=True)
                return
            bench_id = result.status.bench_id
            if not bench_id:
                raise RuntimeError(f"Upload ended without spec ID: {result.status}")
            data = bound_state(digest)
            data["specs"][variant]["bench_id"] = bench_id
            save_state(data)
            require_ready_spec(client, data, variant)
            print(variant, "ready spec", bench_id, links.spec(project, bench_id), flush=True)


def diagnose(client: Client, project: str, links: PlatformLinks,
             digest: str, variant: str) -> None:
    data = bound_state(digest)
    bench_id = require_ready_spec(client, data, variant)
    record = data["diagnostics"].setdefault(variant, {})
    if not record.get("diagnostic_id"):
        if record.get("submitted"):
            raise RuntimeError("Diagnostic receipt may be lost; reconcile before resubmitting")
        record["submitted"] = True
        save_state(data)
        receipt = client.diagnostics.start_benchmark(
            bench_id=bench_id, base_model_slug=MODEL, options=OPTIONS,
        )
        record["diagnostic_id"] = receipt.benchmark_diagnostic_id
        save_state(data)
    print(variant, "diagnostic", record["diagnostic_id"],
          links.spec(project, bench_id), flush=True)


def native_diagnostic(client: Client, diagnostic_id: str) -> tuple[bool, object]:
    status = client.diagnostics.get_status(diagnostic_id)
    if status.status != "completed":
        return False, status
    report = client.diagnostics.get_diagnostics(diagnostic_id)
    clean = (not report.failure and bool(report.tasks) and
             all(task.status == "completed" and task.termination_reason == "ENV_DONE"
                 and task.reward is not None for task in report.tasks))
    return clean, report


def require_diagnostics(client: Client, data: dict) -> None:
    for variant in VARIANTS:
        diagnostic_id = data["diagnostics"].get(variant, {}).get("diagnostic_id")
        if not diagnostic_id:
            raise RuntimeError(f"Need {variant} diagnostic")
        clean, report = native_diagnostic(client, diagnostic_id)
        if not clean:
            raise RuntimeError(f"{variant} diagnostic is not clean: {report}")
        if report.base_model_slug != MODEL:
            raise RuntimeError(f"{variant} diagnostic used {report.base_model_slug}")
        bench_id = require_ready_spec(client, data, variant)
        tasks = {task.task_id: task for task in
                 client.specs.tasks.list(bench_id, split="test", limit=100)}
        seats = set()
        for result in report.tasks:
            task = tasks.get(result.task_id)
            match = (re.search(r"--episode-id (\d+) ", task.run_command)
                     if task is not None else None)
            if match is None:
                raise RuntimeError(f"{variant} diagnostic has an unknown task")
            seats.add(int(match.group(1)) % 2)
        if seats != {0, 1}:
            raise RuntimeError(f"{variant} diagnostic lacks both actor seats")


def evaluate(client: Client, project: str, links: PlatformLinks,
             digest: str, variant: str) -> None:
    data = bound_state(digest)
    require_diagnostics(client, data)
    verified_checkpoint(client, project=project, training_id=SOURCE_TRAINING_ID,
                        checkpoint_id=STEP49_CHECKPOINT_ID)
    bench_id = require_ready_spec(client, data, variant)
    record = data["evals"].setdefault(variant, {})
    if not record.get("run_id"):
        request = {"kind": "eval", "variant": variant, "bench_id": bench_id,
                   "model": MODEL, "checkpoint_id": STEP49_CHECKPOINT_ID,
                   "opponent": OPPONENT_DEPLOYMENT_ID, "options": OPTIONS}
        receipt = client.evals.create(
            bench_id=bench_id, base_model_slug=MODEL, task_split="test",
            parent_checkpoint_id=STEP49_CHECKPOINT_ID, options=OPTIONS,
            display_name=f"8-ball relative aim {variant}: step49, 80 games",
            idempotency_key=idempotency_key(request),
        )
        record["run_id"] = receipt.eval_run_id
        save_state(data)
    print(variant, "evaluation", record["run_id"],
          links.evaluation(record["run_id"]), flush=True)


def status(client: Client, project: str, links: PlatformLinks, digest: str) -> None:
    data = bound_state(digest)
    for variant in VARIANTS:
        spec = data["specs"].get(variant, {})
        if spec.get("bench_id"):
            print(variant, "spec", spec["bench_id"],
                  "ready", client.specs.retrieve_readiness(spec["bench_id"]).ready,
                  links.spec(project, spec["bench_id"]))
        elif spec.get("operation_id"):
            print(variant, "upload pending", spec["operation_id"])
        diagnostic = data["diagnostics"].get(variant, {})
        if diagnostic.get("diagnostic_id"):
            report = client.diagnostics.get_status(diagnostic["diagnostic_id"])
            print(variant, "diagnostic", diagnostic["diagnostic_id"], report.status)
        eval_record = data["evals"].get(variant, {})
        if eval_record.get("run_id"):
            run_id = eval_record["run_id"]
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print(variant, "eval", run_id, run.status,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  "remaining", progress.remaining_rollouts,
                  links.evaluation(run_id))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "upload", "diagnose", "eval", "status"))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--wait-seconds", type=int, default=45)
    args = parser.parse_args()
    digest = digest_now()
    if args.command == "check":
        print("runtime_sha256", digest)
        print("checkpoint", STEP49_CHECKPOINT_ID, "opponent", OPPONENT_DEPLOYMENT_ID)
        print("options", json.dumps(OPTIONS, sort_keys=True))
        for variant in VARIANTS:
            spec = build_spec(variant, OPPONENT_DEPLOYMENT_ID)
            print(variant, spec.name, len(spec.tasks), "test tasks")
        return
    if args.command in {"diagnose", "eval"} and not args.variant:
        parser.error(f"{args.command} requires --variant")
    if not 0 < args.wait_seconds <= 60:
        parser.error("--wait-seconds must be 1..60")
    client = checked_client()
    project = project_id(client)
    links = PlatformLinks.from_client(client)
    if args.command == "upload":
        upload(client, project, links, digest, wait_seconds=args.wait_seconds)
    elif args.command == "diagnose":
        diagnose(client, project, links, digest, args.variant)
    elif args.command == "eval":
        evaluate(client, project, links, digest, args.variant)
    else:
        status(client, project, links, digest)


if __name__ == "__main__":
    main()
