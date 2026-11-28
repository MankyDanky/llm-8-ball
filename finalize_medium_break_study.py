"""Strictly audit the medium break study and save its local JSON report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from trajectory import Client

from match_cloud_break_v11_medium import (
    GAME_COUNT, MODELS, _costs, audit_run, compare_full, read_state,
    verify_cloud,
)
from match_cloud_break_v11_run import read_state as read_v11_state


REPORT = Path(__file__).with_name("medium_break_study_report.json")
LINK_PREFIX = "https://platform.trajectory.ai/sf-hackathon/evaluate/runs"


def refresh_billing(client: Client, report: dict) -> None:
    posted, costs = _costs(client)
    billing = report.setdefault("billing", {})
    billing["posted_total_usd_at_last_refresh"] = round(posted, 2)
    billing["full_cost_usd"] = {
        name: costs.get(run_id)
        for name, run_id in report["full_eval_ids"].items()
    }
    full = billing["full_cost_usd"]
    billing["combined_full_cost_usd"] = (
        round(sum(full.values()), 6) if all(value is not None for value in full.values())
        else None
    )
    if report.get("strict_native_audit_passed"):
        report["status"] = (
            "complete_with_posted_billing" if billing["combined_full_cost_usd"] is not None
            else "audited_awaiting_posted_full_billing"
        )
    report["updated_at_utc"] = datetime.now(timezone.utc).isoformat()


def save(report: dict) -> None:
    temp = REPORT.with_name(REPORT.name + ".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temp.replace(REPORT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--billing-only", action="store_true")
    args = parser.parse_args()

    report = json.loads(REPORT.read_text())
    state = read_state()
    if report.get("full_eval_ids") != state.get("full") or set(state.get("full", {})) != set(MODELS):
        raise RuntimeError("Report and submitted full eval identities differ")
    client = Client()
    if not args.billing_only:
        task_ids = verify_cloud(client)
        baselines = read_v11_state().get("evals", {})
        if set(baselines) != set(MODELS):
            raise RuntimeError("Minimal evaluation identities are incomplete")
        comparisons = {}
        for name in MODELS:
            medium = audit_run(client, state["full"][name], name, "full", task_ids)
            minimal = audit_run(client, baselines[name], name, "full", task_ids,
                                minimal=True)
            comparison = compare_full(medium, minimal, task_ids)
            if medium["native_games"] != GAME_COUNT or minimal["native_games"] != GAME_COUNT:
                raise RuntimeError("Incomplete paired native evaluation")
            comparison["medium_url"] = f"{LINK_PREFIX}/{medium['run_id']}/trajectories"
            comparison["minimal_url"] = f"{LINK_PREFIX}/{minimal['run_id']}/trajectories"
            comparisons[name] = comparison
        report["full_comparison"] = comparisons
        report["strict_native_audit_passed"] = True
    elif not report.get("strict_native_audit_passed"):
        raise RuntimeError("Billing refresh requires an existing strict native audit")

    refresh_billing(client, report)
    save(report)
    print(json.dumps({
        "status": report["status"],
        "strict_native_audit_passed": report.get("strict_native_audit_passed", False),
        "full_cost_usd": report["billing"]["full_cost_usd"],
        "comparisons": {
            name: {
                "minimal_actor_wins": item["minimal_actor_wins"],
                "medium_actor_wins": item["medium_actor_wins"],
                "delta": item["mean_actor_score_delta_medium_minus_minimal"],
                "delta_95_ci": item["paired_rack_bootstrap_95_percent_interval"],
            }
            for name, item in report.get("full_comparison", {}).items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
