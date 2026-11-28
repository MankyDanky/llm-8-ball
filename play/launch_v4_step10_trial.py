"""Serve the v4 pilot step-10 checkpoint in a separate local pool game.

Supply a Trajectory *test deployment* for the pinned checkpoint. This launcher
checks the deployment before replacing itself with the existing game server.
It never creates a deployment or changes the step-49 game on port 8767.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRIAL_PORT = 8768
ORG_KEY = "sf-hackathon"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
CHECKPOINT_ID = "cpt_895e7d7b-9b0a-4bfd-b806-2a4e3d376684"
MODEL = "Qwen/Qwen3.6-35B-A3B"


def verify_deployment(client: object, deployment_id: str) -> None:
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Select the {ORG_KEY} Trajectory organization")
    deployment = client.deployments.retrieve(deployment_id)
    if (deployment.deployment_id != deployment_id or
            deployment.agent_id != PROJECT_ID or
            deployment.checkpoint_id != CHECKPOINT_ID or
            deployment.checkpoint_step != 10 or
            deployment.base_model_slug != MODEL or
            deployment.role != "test" or
            deployment.is_active is not False or
            deployment.status != "DEPLOYED" or
            not deployment.test_model_slug):
        raise RuntimeError(
            "Deployment must be a ready test endpoint for the v4 pilot "
            f"step-10 checkpoint {CHECKPOINT_ID}"
        )


def require_free_trial_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        if connection.connect_ex(("127.0.0.1", TRIAL_PORT)) == 0:
            raise RuntimeError(f"Trial port {TRIAL_PORT} is already in use")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-id", required=True,
                        help="Ready Trajectory test deployment for the pinned step-10 checkpoint")
    args = parser.parse_args()
    if not args.deployment_id.startswith("dpy_"):
        parser.error("--deployment-id must be a Trajectory dpy_ identifier")

    require_free_trial_port()
    from trajectory import Client

    verify_deployment(Client(), args.deployment_id)
    command = [sys.executable, str(ROOT / "play" / "server.py"),
               "--shot-spec", "v3", "--bot-prompt", "prompt-v14",
               "--deployment-id", args.deployment_id,
               "--port", str(TRIAL_PORT)]
    print(f"Step-10 trial: http://127.0.0.1:{TRIAL_PORT}", flush=True)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
