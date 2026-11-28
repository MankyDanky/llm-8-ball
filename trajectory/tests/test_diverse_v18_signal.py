"""Offline tests for exact-prompt grouping, split integrity, and cost gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from diverse_collection_v5.reward import grade_response
from diverse_collection_v18_signal.harness import REWARD_NAME, pinned_state
from diverse_collection_v18_signal.manifest import (EXPECTED_MANIFEST_SHA256,
                                                    manifest, rows_for)
from diverse_collection_v18_signal.protocol import messages, prompt_sha256
from diverse_collection_v18_signal.report import replay_native_record, signal_summary
from diverse_collection_v18_signal.spec import (build_spec, evaluation_options,
                                                evaluation_selection,
                                                require_submission_ready, task_name)
from diverse_collection_v18_signal_screen import budget_preflight
import diverse_collection_v18_signal_screen as screen
import diverse_collection_v18_signal_paid as paid


class V18SignalTests(unittest.TestCase):
    def test_manifest_full_has_required_strata_rare_and_disjoint_racks(self) -> None:
        selected = manifest()
        self.assertEqual(selected["nominations_pending_mining"],
                         selected["v17_live_protocol_pending"])
        self.assertEqual(len(rows_for("full1608")), 201)
        self.assertEqual(len(rows_for("fallback640")), 80)
        full = rows_for("full1608")
        self.assertEqual(Counter(row["bucket"] for row in full),
                         {"hard-provisional": 75, "anchor": 30,
                          "development": 60, "rare": 36})
        self.assertEqual(len({row["rack_seed"] for row in full}), 201)
        self.assertFalse({row["rack_seed"] for row in full if row["split"] == "train"} &
                         {row["rack_seed"] for row in full if row["split"] == "test"})
        self.assertEqual({row["scenario"] for row in full if row["source"] == "v6"},
                         {"broad_open", "broad_solids", "broad_stripes",
                          "eight_solids", "eight_stripes", "last1_solids",
                          "last1_stripes", "last2_solids", "last2_stripes",
                          "bih_open", "bih_solids", "bih_stripes",
                          "hard_no_clear", "hard_cut", "break"})

    def test_one_task_gets_eight_identical_native_repeats(self) -> None:
        mode, profile = "full1608", "pilot-v14-4096"
        spec = build_spec(mode, profile)
        self.assertEqual(len(spec.tasks), 201)
        self.assertEqual(evaluation_options(mode)["val_trajectories_per_task"], 8)
        self.assertEqual(evaluation_selection(mode), {
            "task_split": "all", "expected_task_count": 201,
            "expected_native_rollouts": 1608, "required_repeats_per_task": 8,
        })
        if manifest()["v17_live_protocol_pending"]:
            with self.assertRaisesRegex(ValueError, "V17 training parent"):
                require_submission_ready(mode, profile)
        elif manifest()["selected_training_profile"] == profile:
            require_submission_ready(mode, profile)
        else:
            with self.assertRaisesRegex(ValueError, "V17 training parent"):
                require_submission_ready(mode, profile)
        row = next(row for row in rows_for(mode) if row["scenario"] == "break")
        state = pinned_state(mode, row["split"], row["source"], row["source_task_id"])
        self.assertEqual(messages(state, profile), messages(state, profile))
        self.assertEqual(prompt_sha256(state, profile), prompt_sha256(state, profile))
        self.assertEqual(sum(task.name == task_name(mode, profile, row)
                             for task in spec.tasks), 1)
        # Both live formats intentionally share the same break observation;
        # the profile remains explicit in task and spec identity.
        self.assertIn(profile, task_name(mode, profile, row))

    def test_hard_planning_caps(self) -> None:
        self.assertLess(Decimal(budget_preflight("full1608")["projected_ceiling_credits"]),
                        Decimal("5"))
        self.assertLess(Decimal(budget_preflight("fallback640")["projected_ceiling_credits"]),
                        Decimal("2"))
        self.assertLess(Decimal(budget_preflight("full1608", diagnostic_shots=4)
                                ["projected_ceiling_credits"]), Decimal("5"))
        with self.assertRaisesRegex(ValueError, "Hard planning preflight failed"):
            budget_preflight("full1608", Decimal("0.002"))
        with self.assertRaisesRegex(ValueError, "Hard planning preflight failed"):
            budget_preflight("fallback640", Decimal("0.002"))

    def test_native_replay_rejects_prompt_drift(self) -> None:
        mode, profile = "full1608", "step49-league-v4-4096"
        row = next(row for row in rows_for(mode) if row["scenario"] == "break")
        state = pinned_state(mode, row["split"], row["source"], row["source_task_id"])
        reply = "{}"  # Malformed action is physically graded zero without a solver call.
        grade = grade_response(reply, state)
        explanation = {"mode": mode, "profile": profile, "split": row["split"],
                       "source": row["source"], "source_task_id": row["source_task_id"],
                       "scenario": row["scenario"], "state_sha256": row["state_sha256"],
                       "prompt_sha256": prompt_sha256(state, profile),
                       "manifest_sha256": EXPECTED_MANIFEST_SHA256,
                       **grade.summary()}
        record = {"trajectory_id": "t-one", "task_name": task_name(mode, profile, row),
                  "task": {"mode": mode, "profile": profile, "split": row["split"],
                           "source": row["source"],
                           "source_task_id": row["source_task_id"]},
                  "status": "completed", "termination_reason": "ENV_DONE",
                  "messages": messages(state, profile) +
                  [{"role": "assistant", "content": reply}],
                  "reward_name": REWARD_NAME, "reward_value": grade.reward,
                  "reward_explanation": json.dumps(explanation)}
        self.assertFalse(replay_native_record(record)["schema_valid"])
        record["messages"][1] = {"role": "user", "content": "changed prompt"}
        with self.assertRaisesRegex(ValueError, "prompt differs"):
            replay_native_record(record)

    def test_native_continuation_difference_is_counted_not_overwritten(self) -> None:
        from diverse_collection_v18_signal import report as native_report

        row = {"split": "train", "source": "v6", "source_task_id": 11,
               "scenario": "broad_open", "bucket": "hard-provisional",
               "state_sha256": "state-11"}
        state = {"turn": 0, "scenario": row["scenario"],
                 "state_sha256": row["state_sha256"]}
        first = {"foul": False, "winner_after": None, "pocket_events": []}
        native_grade = {"reward": .98, "kind": "continued_game",
                        "schema_valid": True, "tactical_reward": .8,
                        "tactical_kind": "retained_called_pot",
                        "continuation_outcome": 1.0, "winner": 0,
                        "followup_shots": 8, "first_event": first,
                        "tactical_metrics": {"positive_spin_gain": 0.0},
                        "invalid_action": None}
        local_grade = {**native_grade, "reward": .08,
                       "continuation_outcome": 0.0, "winner": 1,
                       "followup_shots": 9,
                       "first_event": {**first, "pocket_events": ()}}
        meta = {"mode": "full1608", "profile": "pilot-v14-4096",
                "split": "train", "source": "v6", "source_task_id": 11,
                "scenario": row["scenario"], "state_sha256": "state-11",
                "prompt_sha256": "prompt-11",
                "manifest_sha256": EXPECTED_MANIFEST_SHA256}
        record = {"trajectory_id": "native-different-winner", "task_name": "case-11",
                  "task": {key: meta[key] for key in
                           ("mode", "profile", "split", "source", "source_task_id")},
                  "status": "completed", "termination_reason": "ENV_DONE",
                  "messages": [{"role": "system", "content": "fixed"},
                               {"role": "user", "content": "table"},
                               {"role": "assistant", "content": "{}"}],
                  "reward_name": REWARD_NAME, "reward_value": .98,
                  "reward_explanation": json.dumps({**meta, **native_grade})}
        with (patch.object(native_report, "pinned_state", return_value=state),
              patch.object(native_report, "rows_for", return_value=(row,)),
              patch.object(native_report, "task_name", return_value="case-11"),
              patch.object(native_report, "messages", return_value=record["messages"][:2]),
              patch.object(native_report, "prompt_sha256", return_value="prompt-11"),
              patch.object(native_report, "grade_response",
                           return_value=SimpleNamespace(summary=lambda: local_grade)),
              patch.object(native_report, "parse_shot",
                           return_value=SimpleNamespace(payload={"angle_deg": 0}))):
            replayed = replay_native_record(record)
            self.assertEqual(replayed["reward"], .98)
            self.assertEqual(replayed["winner"], 0)
            self.assertTrue(replayed["local_continuation_divergence"])
            self.assertTrue(replayed["local_followup_shots_changed"])
            self.assertEqual(replayed["local_continuation_reward"], .08)
            corrupt = {**native_grade, "reward": .97}
            record["reward_explanation"] = json.dumps({**meta, **corrupt})
            record["reward_value"] = .97
            with self.assertRaisesRegex(ValueError, "arithmetic"):
                replay_native_record(record)

    def test_cross_prompt_variation_cannot_count_as_group_signal(self) -> None:
        mode, profile = "fallback640", "step49-league-v4-4096"
        rows = []
        for manifest_row in rows_for(mode):
            for repeat in range(8):
                rows.append({
                    "trajectory_id": f"{manifest_row['source']}-{manifest_row['split']}-"
                                     f"{manifest_row['source_task_id']}-{repeat}",
                    "task_name": task_name(mode, profile, manifest_row),
                    "mode": mode, "profile": profile, "split": manifest_row["split"],
                    "source": manifest_row["source"],
                    "source_task_id": manifest_row["source_task_id"],
                    "scenario": manifest_row["scenario"],
                    "bucket": manifest_row["bucket"],
                    "state_sha256": manifest_row["state_sha256"],
                    "prompt_sha256": "same-prompt", "schema_valid": True,
                    "first_shot_foul": False, "reward": 0.5, "winner": None,
                    "action": {"angle_deg": 0}, "tactical_kind": "other",
                    "tactical_metrics": {},
                    "native_reward_arithmetic_valid": True,
                    "local_continuation_divergence": False,
                    "local_followup_shots_changed": False,
                })
        summary = signal_summary(rows, mode, profile)
        self.assertEqual(summary["eligible_train_groups"], 0)
        self.assertFalse(summary["long_training_authorized"])
        rows[1]["prompt_sha256"] = "different-seed"
        with self.assertRaisesRegex(ValueError, "exactly one task and prompt"):
            signal_summary(rows, mode, profile)
        rows[1]["prompt_sha256"] = "same-prompt"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            signal_summary(rows[:-1], mode, profile)

    def test_paid_create_request_explicit_all_and_exact_native_counts(self) -> None:
        self.assertEqual(paid.RECONCILED_WALLET_FLOOR + paid.MINING_HOLD +
                         paid.SCREEN_HOLD, Decimal("517.3128"))
        with patch.object(paid, "_request_key", return_value="fixed-idempotency-key"):
            request = paid.eval_create_request("pilot-v14-4096", "bm_pinned")
        self.assertEqual(request["task_split"], "all")
        self.assertEqual(request["options"]["val_num_tasks"], 201)
        self.assertEqual(request["options"]["val_trajectories_per_task"], 8)
        mapping = {f"task-{index}": {} for index in range(201)}
        items = [SimpleNamespace(task_id=task_id,
                                 trajectory_id=f"{task_id}-draw-{draw}")
                 for task_id in mapping for draw in range(8)]
        paid.verify_native_task_counts(items, mapping)
        with self.assertRaisesRegex(ValueError, "all 201 tasks"):
            paid.verify_native_task_counts(items[:-1], mapping)
        duplicate = items.copy()
        duplicate[-1] = SimpleNamespace(task_id=items[-1].task_id,
                                        trajectory_id=items[-2].trajectory_id)
        with self.assertRaisesRegex(ValueError, "distinct trajectories"):
            paid.verify_native_task_counts(duplicate, mapping)

    def test_paid_report_parallel_export_is_sorted_and_resumable(self) -> None:
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "native.jsonl"
            items = [SimpleNamespace(task_id="task-b", trajectory_id="tid-b", reward=.2),
                     SimpleNamespace(task_id="task-a", trajectory_id="tid-a", reward=.2)]
            mapping = {task: {"task_name": task, "task": {}}
                       for task in ("task-a", "task-b")}
            rewards = {item.trajectory_id: SimpleNamespace(task_id=item.task_id,
                                                          reward=.2)
                       for item in items}
            retrieve = Mock(return_value=SimpleNamespace())
            client = SimpleNamespace(trajectories=SimpleNamespace(retrieve=retrieve))
            with (patch.object(paid, "_read", return_value={"bench_id": "bench",
                                                            "eval_id": "eval"}),
                  patch.object(paid, "checked_client", return_value=client),
                  patch.object(paid, "verify_eval",
                               return_value=(mapping, {"items": items,
                                                       "reward_by_id": rewards})),
                  patch.object(paid, "_export_path", return_value=export),
                  patch.object(paid, "_native_record", side_effect=lambda item, *_:
                               {"trajectory_id": item.trajectory_id}),
                  patch.object(paid, "ingest"),
                  patch.object(paid, "read_offline_state",
                               return_value={"rows": {"tid-a": {"reward": .2},
                                                      "tid-b": {"reward": .2}}}),
                  patch.object(paid, "offline_report",
                               return_value={"summary": {"native_rollouts": 1608,
                                                          "prompt_groups": 201}})):
                paid.report("pilot-v14-4096")
                self.assertEqual([json.loads(line)["trajectory_id"] for line in
                                  export.read_text().splitlines()], ["tid-a", "tid-b"])
                paid.report("pilot-v14-4096")
                self.assertEqual(retrieve.call_count, 2)

    def test_progressive_report_audits_only_completed_scored_native_rows(self) -> None:
        from unittest.mock import Mock

        profile = "pilot-v14-4096"
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "native.jsonl"
            items = [SimpleNamespace(task_id="task-b", trajectory_id="tid-b",
                                     status="completed", termination_reason="ENV_DONE",
                                     reward=.2),
                     SimpleNamespace(task_id="task-a", trajectory_id="tid-a",
                                     status="completed", termination_reason="ENV_DONE",
                                     reward=.2),
                     SimpleNamespace(task_id="task-a", trajectory_id="tid-pending",
                                     status="running", termination_reason=None,
                                     reward=None)]
            mapping = {task: {"task_name": task, "task": {}}
                       for task in ("task-a", "task-b")}
            run = SimpleNamespace(status="running", agent_id=paid.PROJECT_ID,
                                  bench_id="bench", base_model_slug=paid.MODEL,
                                  parent_checkpoint_id=paid.CANDIDATE_CHECKPOINT_ID,
                                  total_rollouts=1608,
                                  task_selection=SimpleNamespace(split="all",
                                                                 selected_task_count=201),
                                  options=SimpleNamespace(**evaluation_options("full1608")))
            progress = SimpleNamespace(total_rollouts=1608, terminal_rollouts=2,
                                       remaining_rollouts=1606)
            retrieve = Mock(return_value=SimpleNamespace())
            client = SimpleNamespace(
                trajectories=SimpleNamespace(list=lambda **_: items,
                                             retrieve=retrieve),
                evals=SimpleNamespace(runs=SimpleNamespace(retrieve=lambda _: run,
                                                          progress=lambda _: progress)))
            rows = {tid: {"reward": .2, "split": "train", "source": "v6",
                          "source_task_id": 11, "local_continuation_divergence": False}
                    for tid in ("tid-a", "tid-b")}
            with (patch.object(paid, "_read", return_value={"bench_id": "bench",
                                                            "eval_id": "eval"}),
                  patch.object(paid, "checked_client", return_value=client),
                  patch.object(paid, "verify_spec", return_value=(mapping, "hash")),
                  patch.object(paid, "_export_path", return_value=export),
                  patch.object(paid, "_native_record", side_effect=lambda item, *_:
                               {"trajectory_id": item.trajectory_id}),
                  patch.object(paid, "ingest"),
                  patch.object(paid, "read_offline_state",
                               return_value={"rows": rows})):
                first = paid.progressive_report(profile)
                second = paid.progressive_report(profile)
            self.assertEqual((first["newly_exported"], second["newly_exported"]),
                             (2, 0))
            self.assertEqual(first["strictly_audited_native_rows"], 2)
            self.assertTrue(first["provisional_only"])
            self.assertTrue(first["full_1608_report_required_for_signal_gate"])
            self.assertNotIn("signal_gates_pass", first)
            self.assertEqual(retrieve.call_count, 2)
            self.assertEqual([json.loads(line)["trajectory_id"] for line in
                              export.read_text().splitlines()], ["tid-a", "tid-b"])

    def test_offline_ingest_reuses_record_hash_without_physics_replay(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "offline-state.json"
            export = root / "native.jsonl"
            export.write_text(json.dumps({"trajectory_id": "tid-one", "version": 1}) + "\n")
            row = {"trajectory_id": "tid-one", "mode": "full1608",
                   "profile": "pilot-v14-4096"}
            with (patch.object(screen, "state_path", return_value=state),
                  patch.object(screen, "replay_native_record", return_value=row) as replay):
                first = screen.ingest(export, "full1608", "pilot-v14-4096")
                second = screen.ingest(export, "full1608", "pilot-v14-4096")
                self.assertEqual((first["added"], second["added"]), (1, 0))
                self.assertEqual(replay.call_count, 1)
                export.write_text(json.dumps({"trajectory_id": "tid-one", "version": 2}) + "\n")
                with self.assertRaisesRegex(ValueError, "changed on resume"):
                    screen.ingest(export, "full1608", "pilot-v14-4096")
                self.assertEqual(replay.call_count, 1)

    def test_offline_ingest_parallel_batch_keeps_hash_and_identity_checks(self) -> None:
        class InlinePool:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def map(self, fn, records, chunksize):
                if chunksize != 1:
                    raise AssertionError("Native replay must keep one-record granularity")
                return map(fn, records)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "offline-state.json"
            export = root / "native.jsonl"
            records = [{"trajectory_id": f"tid-{i}", "version": 1}
                       for i in range(screen.AUDIT_PARALLEL_MIN_ROWS)]
            export.write_text("\n".join(json.dumps(record) for record in
                                        [*records, records[0]]) + "\n")
            def replay_row(record):
                return {"trajectory_id": record["trajectory_id"],
                        "mode": "full1608", "profile": "pilot-v14-4096"}
            with (patch.object(screen, "state_path", return_value=state),
                  patch.object(screen, "ProcessPoolExecutor",
                               return_value=InlinePool()) as executor,
                  patch.object(screen, "replay_native_record",
                               side_effect=replay_row) as replay):
                first = screen.ingest(export, "full1608", "pilot-v14-4096")
                second = screen.ingest(export, "full1608", "pilot-v14-4096")
            self.assertEqual((first["added"], second["added"]), (len(records), 0))
            self.assertEqual(replay.call_count, len(records))
            executor.assert_called_once()
            saved = json.loads(state.read_text())
            self.assertEqual(len(saved["record_sha256_by_id"]), len(records))

    def test_paid_wallet_keeps_mining_and_screen_holds(self) -> None:
        profile = "step49-league-v4-4096"
        with (patch.object(paid, "require_submission_ready"),
              patch.object(paid, "budget_preflight"),
              patch.object(paid, "_hold_record", return_value={"hold_credits": "5"}),
              patch.object(paid, "read_v16_state", return_value={}),
              patch.object(paid, "reconciled_pilot_bill",
                           return_value=(Decimal("1.2"), Decimal("0.65"))),
              patch.object(paid, "source_checkpoint"),
              patch.object(paid, "checked_protected_wallet") as wallet):
            wallet.return_value = (Decimal("517.3127"), "fresh", Decimal(0))
            with self.assertRaisesRegex(ValueError, "does not cover protected"):
                paid.paid_preflight(object(), profile, "517.3127", "fresh-time")
            wallet.return_value = (Decimal("517.3128"), "fresh", Decimal(0))
            quote = paid.paid_preflight(object(), profile, "517.3128", "fresh-time")
        self.assertEqual(quote["protected_floor_plus_new_hold_credits"],
                         "517.3128")

    def test_paid_hold_record_pins_both_holds_and_floor(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "ledger.md"
            record = Path(folder) / "hold.json"
            ledger.write_text("frozen budget ledger\n")
            hold = {"screen": "v18-full1608", "hold_credits": "5",
                    "mining_hold_credits": "4",
                    "combined_forward_floor_credits": "517.3128",
                    "ledger_sha256": paid._sha(ledger.read_bytes())}
            record.write_text(json.dumps(hold))
            with patch.object(paid, "HOLD_RECORD", record), patch.object(paid, "LEDGER", ledger):
                self.assertEqual(paid._hold_record(), hold)
                for changed in ({"mining_hold_credits": "0"},
                                {"combined_forward_floor_credits": "513.3128"}):
                    record.write_text(json.dumps({**hold, **changed}))
                    with self.assertRaisesRegex(ValueError, "screen and mining holds"):
                        paid._hold_record()

    def test_development_signal_requires_nonbreak_breadth(self) -> None:
        mode, profile = "full1608", "step49-league-v4-4096"
        dev_keys = {(row["split"], row["source"], row["source_task_id"])
                    for row in rows_for(mode)
                    if row["split"] == "test" and
                    row["scenario"] in {"broad_open", "broad_solids"}}
        self.assertEqual(len(dev_keys), 8)
        rows = []
        for manifest_row in rows_for(mode):
            key = (manifest_row["split"], manifest_row["source"],
                   manifest_row["source_task_id"])
            for repeat in range(8):
                varied = key in dev_keys and repeat >= 4
                rows.append({
                    "trajectory_id": f"{key}-{repeat}",
                    "task_name": task_name(mode, profile, manifest_row),
                    "mode": mode, "profile": profile, "split": manifest_row["split"],
                    "source": manifest_row["source"],
                    "source_task_id": manifest_row["source_task_id"],
                    "scenario": manifest_row["scenario"],
                    "bucket": manifest_row["bucket"],
                    "state_sha256": manifest_row["state_sha256"],
                    "prompt_sha256": f"fixed-{key}", "schema_valid": True,
                    "first_shot_foul": False,
                    "reward": 1.0 if varied else 0.0,
                    "winner": None,
                    "action": {"angle_deg": 1 if varied else 0},
                    "tactical_kind": "other", "tactical_metrics": {},
                    "native_reward_arithmetic_valid": True,
                    "local_continuation_divergence": False,
                    "local_followup_shots_changed": False,
                })
        summary = signal_summary(rows, mode, profile)
        self.assertTrue(summary["gates"]["development_joint_signal_at_least_eight_groups"])
        self.assertFalse(summary["gates"]["development_joint_signal_four_nonbreak_strata"])
        for row in rows[:32]:
            row["local_continuation_divergence"] = True
        summary = signal_summary(rows, mode, profile)
        self.assertEqual(summary["local_continuation_mismatch_limit"], 32)
        self.assertTrue(summary["gates"]["local_continuation_winner_reward_mismatch_at_most_2pct"])
        self.assertEqual(len(summary["local_continuation_mismatch_trajectory_ids"]), 32)
        rows[32]["local_continuation_divergence"] = True
        summary = signal_summary(rows, mode, profile)
        self.assertFalse(summary["gates"]["local_continuation_winner_reward_mismatch_at_most_2pct"])


if __name__ == "__main__":
    unittest.main()
