"""Offline contract and cost checks for the unsubmitted search24 pilot."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import load_pilot_state
from decision_v11_run import MODEL
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from search_guided_pilot_v1.audit import (EVAL_OPTIONS, TRAIN_OPTIONS,
                                          audit_training, paired_checkpoint_gate)
from search_guided_v1.calibration_audit import audit_case
from search_guided_v1.harness import REWARD_NAME, play_game
from search_guided_v1.spec import build_spec
from search_guided_v1_pilot import (FROZEN_EVAL_MANIFEST_SHA256,
                                    FROZEN_TRAIN_MANIFEST_SHA256,
                                    calibration_report, cost_gate,
                                    local_identity, manifest_sha256,
                                    require_state, verify_spec)


class SearchGuidedPilotTests(unittest.TestCase):
    def test_cold_state_accepts_all_pinned_identity_fields(self) -> None:
        identity = {"runtime_sha256": "runtime", "train_manifest_sha256": "train",
                    "eval_manifest_sha256": "eval"}
        with patch("search_guided_v1_pilot.read_state", return_value={}):
            saved = require_state(identity)
        for key, value in identity.items():
            self.assertEqual(saved[key], value)
        with patch("search_guided_v1_pilot.read_state",
                   return_value={"train_manifest_sha256": "wrong"}):
            with self.assertRaisesRegex(RuntimeError, "train_manifest_sha256"):
                require_state(identity)

    def test_exact_split_and_runtime_pins(self) -> None:
        identity = local_identity()
        self.assertEqual(identity["train_manifest_sha256"], FROZEN_TRAIN_MANIFEST_SHA256)
        self.assertEqual(identity["eval_manifest_sha256"], FROZEN_EVAL_MANIFEST_SHA256)
        self.assertEqual(manifest_sha256("train"), FROZEN_TRAIN_MANIFEST_SHA256)
        self.assertEqual(manifest_sha256("eval"), FROZEN_EVAL_MANIFEST_SHA256)
        train = build_spec(purpose="train")
        evaluation = build_spec(purpose="eval")
        self.assertEqual((len(train.tasks), len(evaluation.tasks)), (765, 825))
        self.assertEqual({int(t.name[-6:]) for t in train.tasks if t.split == "test"},
                         set(range(15)))
        self.assertEqual({int(t.name[-6:]) for t in evaluation.tasks if t.split == "test"},
                         set(range(75)))
        for name in ("reasoning_effort", "temperature", "top_p",
                     "max_output_tokens_per_turn", "max_output_tokens_per_trajectory",
                     "max_turns_per_trajectory", "trajectory_timeout_seconds"):
            self.assertEqual(TRAIN_OPTIONS[name], EVAL_OPTIONS[name])
            self.assertEqual(TRAIN_OPTIONS["val_" + name], EVAL_OPTIONS[name])

    def test_train_split_native_replay_uses_same_playable_controls(self) -> None:
        state = load_pilot_state(0, "train")
        policy = GuardedSearchOpponent(8)
        steps = []

        def reply(game, shot):
            raw = policy(game.task())
            steps.append(SimpleNamespace(messages=[
                SimpleNamespace(role="system", content=SYSTEM_PROMPT),
                SimpleNamespace(role="user", content=observation(game, shot)),
                SimpleNamespace(role="assistant", content=raw)]))
            return raw, None

        reward, summary = play_game(state, reply)
        item = SimpleNamespace(task_id="train-0", trajectory_id="tid-train-0",
                               reward=reward)
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id=item.task_id, reward=reward,
                                num_steps=len(steps), steps=steps,
                                reward_components=[SimpleNamespace(
                                    name=REWARD_NAME, value=reward, weight=1.0,
                                    scaled_value=reward,
                                    explanation=json.dumps(summary))])
        row = audit_case(item, actor, state_id=0, split="train")
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["state_sha256"], state["state_sha256"])
        self.assertGreater(row["actor_calls"], 0)

    def test_remote_train_manifest_rejects_task_drift(self) -> None:
        local = build_spec(purpose="train")
        tasks = [SimpleNamespace(
            label=task.name, split=task.split, task_id=f"task-{index}",
            runtime_id="one-runtime", build_status="ready",
            run_command=task.run_command, env_vars={},
            task_categories=[SimpleNamespace(label=tag) for tag in task.tags])
            for index, task in enumerate(local.tasks)]
        specs = SimpleNamespace(
            retrieve=lambda bench_id: SimpleNamespace(
                name=local.name, description=local.description, agent_id="project"),
            retrieve_readiness=lambda bench_id: SimpleNamespace(ready=True),
            tasks=SimpleNamespace(list=lambda bench_id, limit: tasks),
            runtimes=SimpleNamespace(list=lambda bench_id: [SimpleNamespace(
                runtime_id="one-runtime", content_hash="cloud-content")]),
        )
        mapping, cloud_hash = verify_spec(SimpleNamespace(specs=specs),
                                          "project", "bench", "train")
        self.assertEqual(len(mapping), 765)
        self.assertEqual(cloud_hash, "cloud-content")
        tasks[-1].run_command += " --drift"
        with self.assertRaises(RuntimeError):
            verify_spec(SimpleNamespace(specs=specs), "project", "bench", "train")

    def test_calibration_report_gate_requires_exact_native_120(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            state_file = folder / "cal-state.json"
            report_file = folder / "report.json"
            state_file.write_text(json.dumps({
                "eval_id": "evr-a", "bench_id": "bm-a",
                "cloud_runtime_content_hash": "cloud-hash"}))
            from search_guided_v1_pilot import (FROZEN_MANIFEST_SHA256,
                                                FROZEN_RUNTIME_SHA256)
            report = {
                "version": "search-guided-v1-calibration-native-report",
                "eval_id": "evr-a", "bench_id": "bm-a",
                "checkpoint_id": "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0",
                "source_training_id": "trn_6ccf4637e4cf4695a86fa98d10de3278",
                "runtime_sha256": FROZEN_RUNTIME_SHA256,
                "manifest_sha256": FROZEN_MANIFEST_SHA256,
                "cloud_runtime_content_hash": "cloud-hash",
                "summary": {"native_env_done_rollouts": 120, "states": 15,
                            "repeats_per_state": 8, "invalid_actor_forfeits": 0,
                            "states_with_valid_distinct_action_outcome_variation": 8,
                            "passes_training_screen": True},
                "cases": [{"state_id": i, "repeat_id": r}
                          for i in range(15) for r in range(8)],
            }
            report_file.write_text(json.dumps(report))
            with patch("search_guided_v1_pilot.CALIBRATION_STATE", state_file):
                value, _ = calibration_report(report_file)
                self.assertEqual(value["eval_id"], "evr-a")
                report["summary"]["states_with_valid_distinct_action_outcome_variation"] = 7
                report_file.write_text(json.dumps(report))
                with self.assertRaises(RuntimeError):
                    calibration_report(report_file)

    def test_cost_gate_uses_same_spec_posted_unit_and_reserve(self) -> None:
        report = {"eval_id": "cal", "summary": {"passes_training_screen": True}}
        with (patch("search_guided_v1_pilot.calibration_report",
                    return_value=(report, "report-sha")),
              patch("search_guided_v1_pilot.require_remote_calibration"),
              patch("search_guided_v1_pilot.in_flight_runs", return_value=[]),
              patch("search_guided_v1_pilot.posted_costs",
                    return_value=(482.0, {"cal": 0.72, "smoke": 0.03}))):
            value = cost_gate(SimpleNamespace(), "project", {"smoke_eval_id": "smoke"},
                              require_smoke_posted=True)
        self.assertTrue(value["passes"])
        self.assertEqual(value["same_spec_per_game_reference_usd"], 0.006)
        self.assertEqual(value["projected_75_game_baseline_usd_with_3x_margin"], 1.35)
        self.assertGreater(value["remaining_rollout_allowance"], 1200)
        with (patch("search_guided_v1_pilot.calibration_report",
                    return_value=(report, "report-sha")),
              patch("search_guided_v1_pilot.require_remote_calibration"),
              patch("search_guided_v1_pilot.in_flight_runs", return_value=[]),
              patch("search_guided_v1_pilot.posted_costs",
                    return_value=(482.0, {"cal": 20.0, "smoke": 1.0}))):
            with self.assertRaises(RuntimeError):
                cost_gate(SimpleNamespace(), "project", {"smoke_eval_id": "smoke"},
                          require_smoke_posted=True)

    def test_cost_gate_requires_posted_pilot_before_candidate_eval(self) -> None:
        report = {"eval_id": "cal", "summary": {"passes_training_screen": True}}
        saved = {"smoke_eval_id": "smoke", "baseline_eval_id": "baseline",
                 "pilot_training_id": "pilot"}
        with (patch("search_guided_v1_pilot.calibration_report",
                    return_value=(report, "report-sha")),
              patch("search_guided_v1_pilot.require_remote_calibration"),
              patch("search_guided_v1_pilot.in_flight_runs", return_value=[]),
              patch("search_guided_v1_pilot.posted_costs",
                    return_value=(482.0, {"cal": 0.72, "smoke": 0.03,
                                          "baseline": 0.45}))):
            with self.assertRaisesRegex(RuntimeError, "pilot bill has not posted"):
                cost_gate(SimpleNamespace(), "project", saved,
                          require_pilot_posted=True)
        with (patch("search_guided_v1_pilot.calibration_report",
                    return_value=(report, "report-sha")),
              patch("search_guided_v1_pilot.require_remote_calibration"),
              patch("search_guided_v1_pilot.in_flight_runs", return_value=[]),
              patch("search_guided_v1_pilot.posted_costs",
                    return_value=(482.0, {"cal": 0.72, "smoke": 0.03,
                                          "baseline": 0.45, "pilot": 12.0}))):
            value = cost_gate(SimpleNamespace(), "project", saved,
                              require_pilot_posted=True)
        self.assertEqual(value["remaining_rollout_allowance"], 75)

    def test_training_audit_counts_every_native_attempt(self) -> None:
        per_step = {
            step: [SimpleNamespace(trajectory_id=f"trajectory-{step}-{index}",
                                   reward=float(index % 2))
                   for index in range(8)]
            for step in range(5)
        }
        summaries = [SimpleNamespace(
            step=step, trajectory_count=8, completed_count=8,
            termination_reasons={"ENV_DONE": 8}, error_count=0,
            incomplete_count=0, correct_count=4, partial_count=0,
            incorrect_count=4, completed_groups=2, group_count=2,
            no_signal_groups=0, used_groups=2, discarded_groups=0,
            pending_groups=0) for step in range(5)]
        heldout = [SimpleNamespace(
            step=step, round_completed=True, expected_samples=15,
            completed_samples=15, loaded_trajectories=15,
            failed_samples=0, cancelled_samples=0, held_out_reward=0.5)
            for step in (0, 5)]
        all_ids = [row.trajectory_id for rows in per_step.values() for row in rows]
        metadata = [SimpleNamespace(trajectory_id=trajectory_id,
                                    status="completed", termination_reason="ENV_DONE")
                    for trajectory_id in all_ids]
        run = SimpleNamespace(status="succeeded", agent_id="project",
                              bench_id="bench", base_model_slug=MODEL,
                              parent_checkpoint_id=(
                                  "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"),
                              options=SimpleNamespace(**TRAIN_OPTIONS))
        progress = SimpleNamespace(status="succeeded", completed_steps=5,
                                   total_steps=5)
        trajectories = SimpleNamespace(
            retrieve=lambda trajectory_id, **kwargs: SimpleNamespace(task_id="task-0"),
            list=lambda **kwargs: metadata)
        client = SimpleNamespace(
            rl=SimpleNamespace(
                runs=SimpleNamespace(
                    retrieve=lambda run_id: run,
                    progress=lambda run_id: progress,
                    list_step_summaries=lambda run_id: summaries,
                    list_step_metrics=lambda run_id: [SimpleNamespace(step=i)
                                                     for i in range(1, 6)]),
                rewards=SimpleNamespace(
                    list_held_out_rewards=lambda run_id: heldout,
                    list_trajectory_rewards=lambda run_id, step: per_step[step])),
            trajectories=trajectories)
        with (patch("search_guided_pilot_v1.audit._task_map",
                    return_value={"task-0": 0}),
              patch("search_guided_pilot_v1.audit.audit_case",
                    side_effect=lambda item, actor, **kwargs: {
                        "reward": item.reward, "invalid_actor": False})):
            result = audit_training(client, project="project", bench_id="bench",
                                    run_id="pilot")
            self.assertEqual(result["attempted_rollouts"], 40)
            self.assertEqual(result["native_env_done_rollouts"], 40)
            self.assertTrue(result["group_signal"]["passed"])
            metadata.append(SimpleNamespace(trajectory_id="ungraded",
                                            status="completed",
                                            termination_reason="ENV_DONE"))
            with self.assertRaisesRegex(RuntimeError, "extra, failed, or missing"):
                audit_training(client, project="project", bench_id="bench",
                               run_id="pilot")

    def test_paired_gate_only_uses_disjoint_independent_ids(self) -> None:
        baseline = {"cases": [{"state_id": i, "state_sha256": f"sha-{i}",
                               "scenario": f"scenario-{i % 15}",
                               "reward": 0.0, "invalid_actor": False}
                              for i in range(75)]}
        candidate = {"cases": [dict(row, reward=1.0 if row["state_id"] >= 15 else 0.0)
                               for row in baseline["cases"]]}
        self.assertTrue(paired_checkpoint_gate(baseline, candidate)["passed"])
        candidate["cases"][15]["state_sha256"] = "wrong"
        with self.assertRaises(RuntimeError):
            paired_checkpoint_gate(baseline, candidate)


if __name__ == "__main__":
    unittest.main()
