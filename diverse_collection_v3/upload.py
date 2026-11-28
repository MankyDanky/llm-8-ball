"""Stage locally by default; upload only with the explicit `push` command."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path

from diverse_collection_v3.packaging import stage_runtime
from diverse_collection_v3.spec import build_spec


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "push"), nargs="?", default="preview")
    parser.add_argument("--train-count", type=int, default=36)
    parser.add_argument("--test-count", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--destination", type=Path,
                        help="Keep the locally staged build context here")
    parser.add_argument("--agent-id", help="Existing Trajectory 8-ball project ID; required for push")
    parser.add_argument("--wallet-balance", help="Fresh sf-hackathon wallet balance for push")
    parser.add_argument("--wallet-checked-at", help="When provider UI balance was checked, ISO8601 UTC")
    parser.add_argument("--wallet-anchor", action="store_true",
                        help="Use the held 542.04 user report for this spec upload only")
    parser.add_argument("--wallet-phase", choices=("upload",),
                        default="upload",
                        help="Upload requires all six native diagnostics to pass")
    args = parser.parse_args()
    if args.command == "push" and not args.agent_id:
        parser.error("push requires --agent-id")
    if args.command == "push":
        from diverse_collection_v3_pilot import (PROJECT_ID, TRAIN_STATES,
                                                 TEST_STATES, audit_all_diagnostics,
                                                 budget_gate, checked_state,
                                                 write_state)
        if (args.agent_id != PROJECT_ID or args.train_count != TRAIN_STATES or
                args.test_count != TEST_STATES or args.repeats != 1):
            parser.error("push requires the exact existing project and 36/12/1 v3 pilot spec")
        if args.wallet_balance is None or (not args.wallet_anchor and
                                           args.wallet_checked_at is None):
            parser.error("push requires a wallet balance and either a fresh "
                         "timestamp or --wallet-anchor")
        _, quote = budget_gate(args.wallet_balance, args.wallet_checked_at,
                               args.wallet_phase,
                               user_anchor=args.wallet_anchor)
        print(json.dumps({"preupload_wallet_gate": quote}, sort_keys=True), flush=True)
    spec = build_spec(train_count=args.train_count, test_count=args.test_count,
                      repeats=args.repeats)
    context = (nullcontext(args.destination) if args.destination else
               tempfile.TemporaryDirectory(prefix="pool-hybrid-v3-"))
    with context as destination:
        root = stage_runtime(destination)
        digest = runtime_digest(root)
        print(json.dumps({"name": spec.name, "tasks": len(spec.tasks),
                          "train_states": args.train_count, "test_states": args.test_count,
                          "repeats": args.repeats, "runtime_sha256": digest,
                          "staged_path": str(root)}, sort_keys=True), flush=True)
        if args.command != "push":
            return
        from trajectory.lib import start_push
        from trajectory.lib.platform_links import PlatformLinks
        from decision_v11_run import checked_client, source_checkpoint

        client = checked_client()
        source_checkpoint(client, args.agent_id)
        saved = checked_state()
        if digest != saved["runtime_sha256"]:
            raise RuntimeError("Upload runtime differs from native pilot runtime")
        audit_all_diagnostics(client, saved)
        idempotency_key = hashlib.sha256(json.dumps({
            "agent_id": args.agent_id, "spec_name": spec.name,
            "train_count": args.train_count, "test_count": args.test_count,
            "repeats": args.repeats, "runtime_sha256": digest,
        }, sort_keys=True).encode()).hexdigest()
        operation = start_push(client, spec, agent_id=args.agent_id, root=root,
                               build_images=True, idempotency_key=idempotency_key)
        print("Upload operation:", operation.id, flush=True)
        result = operation.result(timeout=45 * 60)
        bench_id = result.status.bench_id
        if not bench_id:
            raise RuntimeError(f"Upload ended without spec ID: {result.status}")
        if saved.get("bench_id") not in (None, bench_id):
            raise RuntimeError("Upload returned a different spec than pinned pilot state")
        saved["bench_id"] = bench_id
        write_state(saved)
        links = PlatformLinks.from_client(client)
        print("Ready spec:", bench_id, links.spec(args.agent_id, bench_id), flush=True)


if __name__ == "__main__":
    main()
