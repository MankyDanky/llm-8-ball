"""Start or stop the local v19 pool game and its exact Trajectory test deployment.

Usage: uv run python -m play.model_control start
       uv run python -m play.model_control stop
       uv run python -m play.model_control status

The server runs in the foreground; closing it leaves the cloud test deployment
available for the next start. ``stop`` shuts down this game's local listener and
removes the test deployment. It never promotes a production model.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client, NotFoundError
from trajectory.lib.platform_links import PlatformLinks


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".trajectory-v19-play-state.json"
LOCK = ROOT / ".trajectory-v19-play-state.lock"
EXTERNAL_STATE = ROOT / ".trajectory-v19-external-ai-gate-state.json"
ORG = "sf-hackathon"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
TRAIN_RUN_ID = "trn_bf507f67e88d44cfa756f441167c1ae3"
CHECKPOINT_ID = "cpt_ff4479c7-e765-4c12-bf24-a89ea3a74ade"
CHECKPOINT_STEP = 5
MODEL = "Qwen/Qwen3.6-35B-A3B"
EXISTING_DEPLOYMENT_ID = "dpy_ebf8889f6adb47908d434f812cc0a6de"
PORT = 8769
URL = f"http://127.0.0.1:{PORT}"
IDENTITY = {"organization_key": ORG, "project_id": PROJECT_ID,
            "training_run_id": TRAIN_RUN_ID, "checkpoint_id": CHECKPOINT_ID,
            "checkpoint_step": CHECKPOINT_STEP, "base_model_slug": MODEL}
ACTIVE_STATUSES = {"PENDING", "DEPLOYING", "DEPLOYED"}
TERMINAL_EVAL_STATUSES = {"completed", "failed", "cancelled", "canceled"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


@contextmanager
def state_lock():
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def read_state() -> dict:
    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    require(not state or state.get("identity") == IDENTITY,
            "Saved play receipt has a different model identity")
    return state or {"schema": 1, "identity": IDENTITY, "generation": 0}


def save_state(state: dict) -> None:
    require(state.get("identity") == IDENTITY, "Refusing to save a mismatched receipt")
    fd, name = tempfile.mkstemp(prefix=".trajectory-v19-play-", dir=ROOT)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(state, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, STATE)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def checked_client(client: object | None = None) -> object:
    client = client or Client()
    organization = client.organizations.retrieve_current()
    require(organization["organization_key"] == ORG,
            f"Select the {ORG} Trajectory organization")
    run = client.rl.runs.retrieve(TRAIN_RUN_ID)
    checkpoint = client.rl.checkpoints.retrieve(TRAIN_RUN_ID,
                                                step_index=CHECKPOINT_STEP)
    require(run.status == "succeeded" and run.agent_id == PROJECT_ID and
            run.base_model_slug == MODEL, "The pinned v19 training run differs")
    require(checkpoint.checkpoint_id == CHECKPOINT_ID and
            checkpoint.training_run_id == TRAIN_RUN_ID and
            checkpoint.step_index == CHECKPOINT_STEP and
            checkpoint.base_model_slug == MODEL and
            checkpoint.is_deployable, "The pinned v19 checkpoint differs")
    return client


def verify_deployment(deployment: object, deployment_id: str,
                      *, ready: bool = False) -> None:
    require(deployment.deployment_id == deployment_id and
            deployment.agent_id == PROJECT_ID and
            deployment.checkpoint_id == CHECKPOINT_ID and
            deployment.checkpoint_step == CHECKPOINT_STEP and
            deployment.base_model_slug == MODEL and
            deployment.role == "test" and
            deployment.is_active is False and
            bool(deployment.test_model_slug),
            f"Deployment {deployment_id} is not the exact v19 step-5 test endpoint")
    if ready:
        require(deployment.status == "DEPLOYED",
                f"Deployment {deployment_id} is {deployment.status}, not ready")


def retrieve_or_none(client: object, deployment_id: str) -> object | None:
    try:
        return client.deployments.retrieve(deployment_id)
    except NotFoundError:
        return None


def matching_deployments(client: object) -> list[object]:
    """Read all pages before creating, so a lost local receipt cannot duplicate serving."""
    matches = []
    cursor = None
    while True:
        kwargs = {"limit": 100}
        if cursor is not None:
            kwargs["cursor"] = cursor
        page = client.deployments.list(**kwargs)
        for deployment in page.items:
            if (deployment.checkpoint_id == CHECKPOINT_ID and
                    deployment.status in ACTIVE_STATUSES and
                    deployment.role == "test" and
                    deployment.is_active is False):
                verify_deployment(deployment, deployment.deployment_id)
                matches.append(deployment)
        if not page.has_more:
            return matches
        require(bool(page.next_cursor) and page.next_cursor != cursor,
                "Deployment listing did not advance")
        cursor = page.next_cursor


def adopt(state: dict, deployment: object) -> object:
    verify_deployment(deployment, deployment.deployment_id)
    state["deployment"] = {"deployment_id": deployment.deployment_id,
                           "test_model_slug": deployment.test_model_slug}
    state.pop("create_attempt", None)
    save_state(state)
    return deployment


def find_existing(client: object, state: dict) -> object | None:
    require(not state.get("delete_requested"),
            "A prior stop is incomplete; run stop again before starting")
    saved_id = state.get("deployment", {}).get("deployment_id")
    for deployment_id in (saved_id, EXISTING_DEPLOYMENT_ID):
        if not deployment_id:
            continue
        deployment = retrieve_or_none(client, deployment_id)
        if deployment is None:
            if deployment_id == saved_id:
                state.pop("deployment", None)
                state["generation"] = int(state.get("generation", 0)) + 1
                save_state(state)
            continue
        verify_deployment(deployment, deployment_id)
        if deployment.status in ACTIVE_STATUSES:
            return adopt(state, deployment)
        require(deployment.status != "CANCELLING",
                f"Deployment {deployment_id} is still being removed; retry later")
        if deployment_id == saved_id and deployment.status in {"FAILED", "CANCELLED"}:
            state.pop("deployment", None)
            state["generation"] = int(state.get("generation", 0)) + 1
            save_state(state)
    matches = matching_deployments(client)
    if not matches:
        return None
    require(len(matches) == 1,
            "Several exact v19 test deployments exist; resolve them before starting")
    return adopt(state, matches[0])


def create_or_reuse(client: object, state: dict) -> object:
    existing = find_existing(client, state)
    if existing is not None:
        return existing
    generation = int(state.get("generation", 0))
    attempt = state.get("create_attempt")
    if not attempt:
        token = f"{ORG}/{PROJECT_ID}/{TRAIN_RUN_ID}/{CHECKPOINT_ID}/play/{generation}"
        attempt = {"generation": generation,
                   "idempotency_key": str(uuid5(NAMESPACE_URL, token)),
                   "test_model_slug": "eb19-play-" +
                   hashlib.sha256(CHECKPOINT_ID.encode()).hexdigest()[:8] +
                   f"-{generation:04x}"}
        state["create_attempt"] = attempt
        save_state(state)  # A timeout after create can safely retry this key.
    require(attempt["generation"] == generation,
            "Saved deployment attempt has a different generation")
    created = client.deployments.create(
        checkpoint_id=CHECKPOINT_ID,
        test_model_slug=attempt["test_model_slug"],
        agent_id=PROJECT_ID,
        idempotency_key=attempt["idempotency_key"],
    )
    require(bool(created.deployment_id), "Trajectory returned no deployment ID")
    deployment = client.deployments.retrieve(created.deployment_id)
    return adopt(state, deployment)


def wait_ready(client: object, deployment_id: str, *, timeout: float = 900,
               interval: float = 10) -> object:
    deadline = time.monotonic() + timeout
    while True:
        deployment = client.deployments.retrieve(deployment_id)
        verify_deployment(deployment, deployment_id)
        if deployment.status == "DEPLOYED":
            return deployment
        require(deployment.status not in {"FAILED", "CANCELLED", "CANCELLING"},
                f"Deployment {deployment_id} is {deployment.status}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Deployment {deployment_id} is still {deployment.status}")
        time.sleep(interval)


def port_is_busy() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        return connection.connect_ex(("127.0.0.1", PORT)) == 0


def process_identity(pid: int) -> tuple[str, str] | None:
    try:
        started = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "lstart="], text=True,
            stderr=subprocess.DEVNULL).strip()
        command = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "command="], text=True,
            stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return None
    return (started, command) if started and command else None


def is_our_server(pid: int, identity: tuple[str, str] | None,
                  deployment_id: str) -> bool:
    if identity is None:
        return False
    _started, command = identity
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    scripts = {"play/server.py", str(ROOT / "play" / "server.py")}
    return (any(token in scripts for token in tokens) and
            argument(tokens, "--deployment-id") == deployment_id and
            argument(tokens, "--port") == str(PORT) and
            argument(tokens, "--shot-spec") == "v3" and
            argument(tokens, "--bot-prompt") == "prompt-v14" and
            argument(tokens, "--bot-protocol") in {None, "one-shot"})


def argument(tokens: list[str], flag: str) -> str | None:
    if tokens.count(flag) != 1:
        return None
    index = tokens.index(flag) + 1
    return tokens[index] if index < len(tokens) else None


def saved_server_running(state: dict, deployment_id: str) -> bool:
    server = state.get("server") or {}
    pid = server.get("pid")
    if not isinstance(pid, int):
        return False
    identity = process_identity(pid)
    return (identity is not None and identity[0] == server.get("started") and
            is_our_server(pid, identity, deployment_id) and port_is_busy())


def matching_server_running(deployment_id: str) -> bool:
    return any(is_our_server(pid, process_identity(pid), deployment_id)
               for pid in listener_pids())


def adopt_running_server(client: object, state: dict) -> str | None:
    """Recognize an existing manual launch of this exact game on the play port."""
    pids = listener_pids()
    if len(pids) != 1:
        return None
    pid = pids[0]
    identity = process_identity(pid)
    if identity is None:
        return None
    try:
        deployment_id = argument(shlex.split(identity[1]), "--deployment-id")
    except ValueError:
        return None
    if not deployment_id or not deployment_id.startswith("dpy_") or not is_our_server(
            pid, identity, deployment_id):
        return None
    deployment = client.deployments.retrieve(deployment_id)
    verify_deployment(deployment, deployment_id, ready=True)
    adopt(state, deployment)
    state["server"] = {"pid": pid, "started": identity[0], "port": PORT}
    save_state(state)
    return deployment_id


def listener_pids() -> list[int]:
    try:
        result = subprocess.run(
            ["lsof", "-t", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN"],
            capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return []
    return [int(line) for line in result.stdout.splitlines() if line.isdigit()]


def stop_local_listener(deployment_id: str) -> None:
    """Only stop the exact local game command, including an older manual launch."""
    pids = listener_pids()
    require(not port_is_busy() or bool(pids),
            f"Port {PORT} is busy but its owner could not be verified")
    for pid in pids:
        identity = process_identity(pid)
        require(is_our_server(pid, identity, deployment_id),
                f"Port {PORT} is used by another process (PID {pid}); stop it first")
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while process_identity(pid) == identity and time.monotonic() < deadline:
            time.sleep(0.1)
        require(process_identity(pid) != identity,
                f"Local game PID {pid} did not stop; deployment was kept")


def require_no_active_external_evals(client: object, deployment_id: str) -> None:
    if not EXTERNAL_STATE.is_file():
        return
    state = json.loads(EXTERNAL_STATE.read_text())
    if state.get("candidate_deployment", {}).get("deployment_id") != deployment_id:
        return
    for stage in state.get("stages", {}).values():
        for eval_id in stage.get("evals", {}).values():
            run = client.evals.runs.retrieve(eval_id)
            require(run.status in TERMINAL_EVAL_STATUSES,
                    f"External evaluation {eval_id} still uses this deployment")


def wait_removed(client: object, deployment_id: str, *, timeout: float = 60,
                 interval: float = 2) -> None:
    deadline = time.monotonic() + timeout
    while True:
        deployment = retrieve_or_none(client, deployment_id)
        if deployment is None:
            return
        verify_deployment(deployment, deployment_id)
        if deployment.status == "CANCELLED":
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Deployment {deployment_id} is still {deployment.status}")
        time.sleep(interval)


def server_command(deployment_id: str) -> list[str]:
    return [sys.executable, str(ROOT / "play" / "server.py"),
            "--port", str(PORT), "--deployment-id", deployment_id,
            "--shot-spec", "v3", "--bot-prompt", "prompt-v14"]


def start(client: object, *, open_browser: bool = True) -> None:
    with state_lock():
        state = read_state()
        require(not state.get("delete_requested"),
                "A prior stop is incomplete; run stop again before starting")
        if port_is_busy():
            saved_id = state.get("deployment", {}).get("deployment_id")
            if saved_id and saved_server_running(state, saved_id):
                deployment = client.deployments.retrieve(saved_id)
                verify_deployment(deployment, saved_id, ready=True)
                print(f"Game already running: {URL}")
                return
            if adopt_running_server(client, state):
                print(f"Game already running: {URL}")
                return
            raise RuntimeError(f"Port {PORT} is busy. Stop the existing game first.")
        deployment = create_or_reuse(client, state)
        print(f"Test deployment: {deployment.deployment_id} "
              f"({PlatformLinks(ORG).deployment(deployment.deployment_id)})",
              flush=True)
        print("Waiting for the test deployment to be ready...", flush=True)
        wait_ready(client, deployment.deployment_id)
        process = subprocess.Popen(server_command(deployment.deployment_id), cwd=ROOT)
        deadline = time.monotonic() + 20
        while not port_is_busy():
            if process.poll() is not None:
                raise RuntimeError(f"Local game exited with status {process.returncode}")
            if time.monotonic() >= deadline:
                process.terminate()
                raise TimeoutError("Local game did not open its port in 20 seconds")
            time.sleep(0.1)
        identity = process_identity(process.pid)
        if (not is_our_server(process.pid, identity, deployment.deployment_id) or
                process.pid not in listener_pids()):
            process.terminate()
            raise RuntimeError("Could not verify local game listener")
        state["server"] = {"pid": process.pid, "started": identity[0],
                           "port": PORT}
        save_state(state)
    print(f"Play against v19 step 5: {URL}", flush=True)
    if open_browser:
        try:
            webbrowser.open(URL)
        except Exception as exc:
            print(f"Browser did not open ({exc}); use {URL}", file=sys.stderr)
    interrupted = False
    try:
        exit_code = process.wait()
    except KeyboardInterrupt:
        interrupted = True
        process.terminate()
        process.wait(timeout=10)
    finally:
        with state_lock():
            state = read_state()
            if state.get("server", {}).get("pid") == process.pid:
                state.pop("server", None)
                save_state(state)
    if not interrupted and exit_code != 0:
        raise RuntimeError(f"Local game exited with status {exit_code}")


def stop(client: object) -> None:
    with state_lock():
        state = read_state()
        saved_id = state.get("deployment", {}).get("deployment_id")
        deployment_id = saved_id or EXISTING_DEPLOYMENT_ID
        deployment = retrieve_or_none(client, deployment_id)
        if deployment is None:
            stop_local_listener(deployment_id)
            if saved_id:
                state.pop("deployment", None)
                state.pop("server", None)
                state.pop("delete_requested", None)
                state["generation"] = int(state.get("generation", 0)) + 1
                save_state(state)
            print("No active v19 play deployment to stop.")
            return
        verify_deployment(deployment, deployment_id)
        if deployment.status in {"CANCELLED", "FAILED"}:
            stop_local_listener(deployment_id)
            if saved_id:
                state.pop("deployment", None)
                state.pop("server", None)
                state.pop("delete_requested", None)
                state["generation"] = int(state.get("generation", 0)) + 1
                save_state(state)
            print(f"Deployment {deployment_id} is already {deployment.status}.")
            return
        require(deployment.status in ACTIVE_STATUSES | {"CANCELLING"},
                f"Unexpected deployment status {deployment.status}")
        require_no_active_external_evals(client, deployment_id)
        stop_local_listener(deployment_id)
        state.pop("server", None)
        state["deployment"] = {"deployment_id": deployment_id,
                               "test_model_slug": deployment.test_model_slug}
        state["delete_requested"] = True
        save_state(state)
        if deployment.status != "CANCELLING":
            client.deployments.delete(deployment_id)
        wait_removed(client, deployment_id)
        # If deletion succeeded but the response was lost, next stop observes
        # CANCELLED/404 and completes this receipt without another delete.
        state.pop("deployment", None)
        state.pop("delete_requested", None)
        state["generation"] = int(state.get("generation", 0)) + 1
        state["last_removed_deployment_id"] = deployment_id
        save_state(state)
        print(f"Removed v19 test deployment {deployment_id}.")


def status(client: object) -> None:
    with state_lock():
        state = read_state()
        deployment_id = state.get("deployment", {}).get("deployment_id") or EXISTING_DEPLOYMENT_ID
        deployment = retrieve_or_none(client, deployment_id)
        if deployment is None:
            print("No v19 test deployment is currently recorded.")
            return
        verify_deployment(deployment, deployment_id)
        print(json.dumps({"deployment_id": deployment_id,
                          "deployment_status": deployment.status,
                          "checkpoint_id": CHECKPOINT_ID,
                          "server_running": matching_server_running(deployment_id),
                          "local_url": URL,
                          "deployment_url": PlatformLinks(ORG).deployment(deployment_id)},
                         indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "status"))
    parser.add_argument("--no-browser", action="store_true",
                        help="Print the local game URL without opening a browser")
    args = parser.parse_args()
    client = checked_client()
    if args.command == "start":
        start(client, open_browser=not args.no_browser)
    elif args.command == "stop":
        stop(client)
    else:
        status(client)


if __name__ == "__main__":
    main()
