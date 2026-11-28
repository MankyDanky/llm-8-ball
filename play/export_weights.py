"""Queue and download the trained checkpoint as a merged Hugging Face model.

Trajectory checkpoint export is a private beta. The first call queues a cloud
merge; later calls resume with the saved export ID.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajectory import Client
from trajectory.lib.beta import download_merged_export


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".trajectory-merged-export.json"
TRAINING_STATE = ROOT / ".trajectory-physics-v2-state.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["queue", "status", "download"])
    args = parser.parse_args()
    client = Client()

    if args.command == "queue":
        checkpoint_id = json.loads(TRAINING_STATE.read_text())["checkpoint_id"]
        export = client.beta.checkpoint_exports.create(
            checkpoint_id, body={"export_type": "merged_model", "precision": "bf16"}
        )
        STATE.write_text(json.dumps({"export_id": export.export_id,
                                     "checkpoint_id": checkpoint_id}, indent=2) + "\n")
    else:
        if not STATE.exists():
            parser.error("Queue a merged export first")
        export_id = json.loads(STATE.read_text())["export_id"]
        export = client.beta.checkpoint_exports.retrieve(export_id)

    print("Export:", export.export_id, export.state, flush=True)
    if args.command == "download":
        if export.state != "ready":
            parser.error("Export is not ready; check status later")
        path = download_merged_export(client, export.export_id, ROOT / "models")
        print("Downloaded merged model:", path, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if getattr(exc, "code", None) == "beta_not_enabled" or "beta_not_enabled" in str(exc):
            raise SystemExit("Trajectory denied checkpoint export (403 beta_not_enabled). "
                             "Ask Trajectory to enable checkpoint downloads and merged exports "
                             "for sf-hackathon, then run this command again.") from None
        raise
