"""Idempotent uploader and checkpoint-v4 prompt gate for league_v7.

Local-only check:
    uv run python league_v7_run.py check
Cloud commands, when explicitly run:
    uv run python league_v7_run.py upload
    uv run python league_v7_run.py eval --variant v4
    uv run python league_v7_run.py eval --variant v7
    uv run python league_v7_run.py status

Both evaluations use the exact playable step-49 35B checkpoint, frozen
step-49 opponent, v4 evaluation settings, and the same staged runtime bytes.
The script does nothing remotely unless a cloud command is invoked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib import get_operation, start_push
from trajectory.lib.platform_links import PlatformLinks

from league_v7.packaging import runtime_digest, stage_runtime
from league_v7.spec import TEST_GAMES, build_pair, build_spec
from league_v7_report import task_map


ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".trajectory-league-v7-state.json"
ORG_KEY = "sf-hackathon"
PROJECT_NAME = "eight-ball-shot-selection"
MODEL = "Qwen/Qwen3.6-35B-A3B"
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
# Staged Docker context hash, including prompt, planner, v4 rules and openings.
# A source edit requires explicit review and a new version or deliberate repin.
FROZEN_SHA256 = "1041d114b90d2120e68787215f44c6c36a4e5be77c9b8daa5f864bd913a54803"


def source_digest() -> str:
    with tempfile.TemporaryDirectory(prefix="pool-league-v7-check-") as folder:
        return runtime_digest(stage_runtime(folder))


def checked_digest() -> str:
    digest = source_digest()
    if digest != FROZEN_SHA256:
        raise RuntimeError(f"Frozen league_v7 runtime changed: {digest} != {FROZEN_SHA256}")
    return digest


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def write_state(value: dict) -> None:
    temporary = STATE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def bound_state(digest: str) -> dict:
    data = read_state()
    if data and data.get("runtime_sha256") != digest:
        raise RuntimeError("Saved league_v7 state belongs to a different runtime")
    if not data:
        data = {"runtime_sha256": digest, "specs": {}, "evals": {}}
        write_state(data)
    return data


def idempotency_key(request: dict) -> str:
    packed = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, "pool-league-v7:" +
                     hashlib.sha256(packed.encode()).hexdigest()))


def checked_client() -> Client:
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {organization}")
    return client


def project_id(client: Client) -> str:
    matches = [item for item in client.projects.list(search=PROJECT_NAME).items
               if item.name == PROJECT_NAME]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one project named {PROJECT_NAME}; found {len(matches)}")
    return matches[0].agent_id


def verify_checkpoint(client: Client, project: str) -> None:
    run = client.rl.runs.retrieve(SOURCE_TRAINING_ID)
    if run.base_model_slug != MODEL or run.agent_id != project:
        raise ValueError("Step-49 source training run has a different model or project")
    for checkpoint in client.rl.checkpoints.list(SOURCE_TRAINING_ID):
        if checkpoint.checkpoint_id == STEP49_CHECKPOINT_ID:
            if (checkpoint.training_run_id != SOURCE_TRAINING_ID or
                    checkpoint.base_model_slug != MODEL or
                    not checkpoint.is_deployable):
                raise ValueError("Step-49 checkpoint metadata does not match")
            return
    raise ValueError("Exact step-49 checkpoint is absent from its source run")


def upload_one(client: Client, project: str, links: PlatformLinks,
               variant: str, root: Path, digest: str, wait_seconds: int) -> bool:
    data = bound_state(digest)
    record = data["specs"].setdefault(variant, {})
    request = {"kind": "upload", "variant": variant, "runtime_sha256": digest,
               "project_id": project, "opponent": OPPONENT_DEPLOYMENT_ID}
    if record.get("bench_id"):
        bench_id = record["bench_id"]
        readiness = client.specs.retrieve_readiness(bench_id)
        print(variant, "spec", bench_id, "ready", readiness.ready,
              links.spec(project, bench_id), flush=True)
        if not readiness.ready:
            raise RuntimeError(f"Spec {bench_id} is not ready: {readiness}")
        return True
    if record.get("operation_id"):
        operation = get_operation(client, record["operation_id"])
    else:
        operation = start_push(
            client,
            build_spec(deployment_id=OPPONENT_DEPLOYMENT_ID,
                       learner_prompt=variant),
            agent_id=project, root=root, build_images=True,
            idempotency_key=idempotency_key(request),
        )
        record["operation_id"] = operation.id
        write_state(data)
    try:
        result = operation.result(timeout=wait_seconds)
    except TimeoutError:
        print(variant, "upload pending", operation.id,
              "(rerun upload to reconnect)", flush=True)
        return False
    bench_id = result.status.bench_id
    if not bench_id:
        raise RuntimeError(f"Upload ended without benchmark ID: {result.status}")
    record["bench_id"] = bench_id
    write_state(data)
    readiness = client.specs.retrieve_readiness(bench_id)
    print(variant, "spec", bench_id, "ready", readiness.ready,
          links.spec(project, bench_id), flush=True)
    if not readiness.ready:
        raise RuntimeError(f"Spec {bench_id} is not ready: {readiness}")
    return True


def upload(client: Client, project: str, links: PlatformLinks,
           digest: str, wait_seconds: int) -> None:
    with tempfile.TemporaryDirectory(prefix="pool-league-v7-upload-") as folder:
        root = stage_runtime(folder)
        if runtime_digest(root) != digest:
            raise RuntimeError("Runtime changed while staging the upload")
        for variant in ("v4", "v7"):
            if not upload_one(client, project, links, variant, root, digest,
                              wait_seconds):
                return


def evaluate(client: Client, project: str, links: PlatformLinks,
             variant: str, digest: str) -> None:
    verify_checkpoint(client, project)
    data = bound_state(digest)
    bench_ids = {}
    for prompt in ("v4", "v7"):
        bench_id = data["specs"].get(prompt, {}).get("bench_id")
        if not bench_id:
            raise RuntimeError(f"Upload the {prompt} spec before evaluation")
        readiness = client.specs.retrieve_readiness(bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Spec {bench_id} is not ready: {readiness}")
        _, opponent_id, _ = task_map(client, bench_id, prompt)
        if opponent_id != OPPONENT_DEPLOYMENT_ID:
            raise RuntimeError(f"Spec {bench_id} has the wrong frozen opponent")
        bench_ids[prompt] = bench_id
    bench_id = bench_ids[variant]
    record = data["evals"].setdefault(variant, {})
    request = {"kind": "eval", "variant": variant, "bench_id": bench_id,
               "model": MODEL, "checkpoint_id": STEP49_CHECKPOINT_ID,
               "opponent": OPPONENT_DEPLOYMENT_ID,
               "task_split": "test", "task_count": TEST_GAMES,
               "options": OPTIONS}
    if not record.get("run_id"):
        receipt = client.evals.create(
            bench_id=bench_id, base_model_slug=MODEL, task_split="test",
            parent_checkpoint_id=STEP49_CHECKPOINT_ID, options=OPTIONS,
            display_name=f"8-ball league v7 {variant} prompt gate: step49, 80 games",
            idempotency_key=idempotency_key(request),
        )
        record["run_id"] = receipt.eval_run_id
        write_state(data)
    print(variant, "evaluation", record["run_id"],
          links.evaluation(record["run_id"]), flush=True)


def status(client: Client, project: str, links: PlatformLinks, digest: str) -> None:
    data = bound_state(digest)
    for variant in ("v4", "v7"):
        record = data["specs"].get(variant, {})
        if bench_id := record.get("bench_id"):
            readiness = client.specs.retrieve_readiness(bench_id)
            print(variant, "spec", bench_id, "ready", readiness.ready,
                  links.spec(project, bench_id))
        elif operation_id := record.get("operation_id"):
            operation = get_operation(client, operation_id)
            print(variant, "upload", operation_id,
                  getattr(operation, "status", "pending"))
        if run_id := data["evals"].get(variant, {}).get("run_id"):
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
    parser.add_argument("command", choices=("check", "upload", "eval", "status"))
    parser.add_argument("--variant", choices=("v4", "v7"),
                        help="Required for eval; run the two variants separately")
    parser.add_argument("--wait-seconds", type=int, default=45)
    args = parser.parse_args()
    digest = checked_digest()
    if args.command == "check":
        control, candidate = build_pair(deployment_id=OPPONENT_DEPLOYMENT_ID)
        print("runtime_sha256", digest)
        print(control.name, len(control.tasks), "test tasks")
        print(candidate.name, len(candidate.tasks), "test tasks")
        print("checkpoint", STEP49_CHECKPOINT_ID, "opponent", OPPONENT_DEPLOYMENT_ID)
        print("options", json.dumps(OPTIONS, sort_keys=True))
        return
    if args.command == "upload" and not 0 < args.wait_seconds <= 60:
        parser.error("--wait-seconds must be 1..60")
    if args.command == "eval" and not args.variant:
        parser.error("eval requires --variant v4 or v7")
    client = checked_client()
    project = project_id(client)
    links = PlatformLinks.from_client(client)
    if args.command == "upload":
        upload(client, project, links, digest, args.wait_seconds)
    elif args.command == "eval":
        evaluate(client, project, links, args.variant, digest)
    else:
        status(client, project, links, digest)


if __name__ == "__main__":
    main()
