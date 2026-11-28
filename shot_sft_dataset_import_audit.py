"""Explain the v4 native-reward vs SFT dataset import count difference.

Read-only Trajectory calls; writes a separate versioned JSON report and does
not change the frozen source audit, dataset, or training runs.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from trajectory import Client


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "shot_sft_dataset_import_audit.json"
RUN_ID = "trn_189a30e22e514d4585641b085ca1e786"
DATASET_ID = "dset_a17f586721ce6fe0c995996f921fdd3b"
OPERATION_ID = "dso_ca839b53df1c43ab5676416d283e86bd"
THRESHOLD = 0.78


def main() -> None:
    client = Client()
    run = client.rl.runs.retrieve(RUN_ID)
    progress = client.rl.runs.progress(RUN_ID)
    summaries = list(client.rl.runs.list_step_summaries(RUN_ID, limit=200))
    last_summary = next((item for item in summaries if item.step == 204), None)
    if run.status != "cancelled" or progress.completed_steps != 204 or \
            last_summary is None:
        raise ValueError("Historical cancelled-run identity changed")
    operation = client.datasets.operations.retrieve(OPERATION_ID)
    dataset = client.datasets.retrieve(DATASET_ID)
    if operation.status != "succeeded" or operation.dataset_id != DATASET_ID:
        raise ValueError("Unexpected dataset import operation")

    eligible = {
        item.trajectory_id: item
        for item in client.trajectories.list(training_run_id=RUN_ID, limit=200)
        if item.termination_reason == "ENV_DONE" and item.reward is not None
        and item.reward >= THRESHOLD
    }
    members = {
        item.trajectory_id: item
        for item in client.datasets.members.list(DATASET_ID, limit=200)
    }
    extras = sorted(members.keys() - eligible.keys())
    missing_ids = sorted(eligible.keys() - members.keys())
    missing = [eligible[trajectory_id] for trajectory_id in missing_ids]
    imported_step_204 = [eligible[tid] for tid in members.keys() & eligible.keys()
                         if eligible[tid].policy_step == 204]
    missing_rows = [{
        "trajectory_id": item.trajectory_id,
        "task_id": item.task_id,
        "policy_step": item.policy_step,
        "created_at": item.created_at,
        "reward": item.reward,
        "termination_reason": item.termination_reason,
        "num_steps": item.num_steps,
    } for item in sorted(missing, key=lambda row: (row.created_at, row.trajectory_id))]
    for item in missing:
        detail = client.trajectories.retrieve(item.trajectory_id,
                                              include_steps=True,
                                              include_reward_components=True)
        if (len(detail.steps or []) != 1 or
                [message.role for message in detail.steps[0].messages or []]
                != ["system", "user", "assistant"] or
                (detail.steps[0].messages or [])[-1].finish_reason != "stop" or
                len(detail.reward_components or []) != 1 or
                detail.reward_components[0].value != item.reward):
            raise ValueError("Missing trajectory is not a fully graded one-shot exchange")
        info = json.loads(detail.reward_components[0].explanation)
        if (not info.get("schema_valid") or info.get("foul") or
                info.get("reward_kind") != "called_pot"):
            raise ValueError("Missing trajectory was not a clean called pot")
    if (len(eligible) != 11737 or len(members) != 11726 or
            len(missing) != 11 or extras or
            {item.policy_step for item in missing} != {204} or
            len({item.task_id for item in missing}) != 3 or
            operation.added_count != 11726 or operation.skipped_count != 0 or
            operation.source_errors or
            dataset.train_count != 11726 or dataset.heldout_count != 0 or
            any(member.split != "train" or member.source_id != RUN_ID
                or member.reward < THRESHOLD for member in members.values())):
        raise ValueError("Dataset import no longer matches frozen count discrepancy")

    report = {
        "version": "shot-sft-dataset-import-audit-v1",
        "source_training_run_id": RUN_ID,
        "source_run_status": run.status,
        "completed_optimizer_steps": progress.completed_steps,
        "native_reward_threshold": THRESHOLD,
        "native_eligible_trajectory_count": len(eligible),
        "dataset_id": DATASET_ID,
        "dataset_status_at_audit": dataset.status,
        "dataset_train_member_count": len(members),
        "dataset_heldout_member_count_at_audit": dataset.heldout_count,
        "dataset_operation_id": OPERATION_ID,
        "operation_status": operation.status,
        "operation_added_count": operation.added_count,
        "operation_skipped_count": operation.skipped_count,
        "operation_source_errors": operation.source_errors,
        "extra_dataset_member_ids": extras,
        "missing_trajectory_count": len(missing),
        "missing_distinct_task_ids": len({item.task_id for item in missing}),
        "missing_trajectory_rows": missing_rows,
        "step_204_native_summary": last_summary.model_dump(exclude_none=True),
        "step_204_native_positive_count": sum(
            item.policy_step == 204 for item in eligible.values()),
        "step_204_imported_positive_count": len(imported_step_204),
        "last_imported_step_204_positive_created_at": max(
            item.created_at for item in imported_step_204),
        "first_missing_step_204_positive_created_at": min(
            item.created_at for item in missing),
        "missing_by_task_id": dict(Counter(item.task_id for item in missing)),
        "interpretation": (
            "All 11 omissions are complete, clean reward-0.78 one-shot attempts "
            "in three trailing policy-step-204 task groups after the last "
            "imported positive attempt. The import operation reports no skips "
            "or source errors. The public SDK does not expose the internal "
            "source-attempt eligibility rule, so attribution to cancellation "
            "tail grouping is an inference, not a confirmed backend cause. "
            "Treat the native dataset's 11,726 members as authoritative."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "report": str(OUTPUT),
        "native_eligible": len(eligible),
        "dataset_members": len(members),
        "missing": len(missing),
        "missing_by_task": report["missing_by_task_id"],
        "last_imported_step204": report["last_imported_step_204_positive_created_at"],
        "first_missing_step204": report["first_missing_step_204_positive_created_at"],
    }, indent=2))


if __name__ == "__main__":
    main()
