"""Offline launch gates for the frozen-continuation decision curriculum."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import decision_v11_run as launch
from decision_v10.dataset import load_pilot_state


class DecisionV11LauncherTests(unittest.TestCase):
    def test_offline_plan_and_step_cap(self) -> None:
        with patch.object(launch, "checked_client", side_effect=AssertionError(
            "Offline plan must not connect to Trajectory")):
            with redirect_stdout(io.StringIO()) as output:
                launch.main(["plan"])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["smoke_test_tasks"], 4)
        self.assertEqual(plan["diagnostic_cases"], 30)
        self.assertEqual(len(plan["calibration_cases"]), 4)
        self.assertEqual({row["actor_seat"] for row in plan["calibration_cases"]},
                         {0, 1})
        self.assertEqual(plan["options"]["num_steps"], 20)
        with self.assertRaisesRegex(ValueError, "hard-capped"):
            launch.train_options(launch.parser().parse_args(["plan", "--steps", "21"]))

    def test_separate_state_and_idempotent_smoke_submission(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "decision-v11-state.json"
        ):
            cloud = Mock(return_value=Obj(eval_run_id="evr_smoke"))
            client = Obj(evals=Obj(create=cloud))
            links = Obj(evaluation=lambda run_id: f"https://example.test/{run_id}")
            with redirect_stdout(io.StringIO()):
                for _ in range(2):
                    launch.start_evaluation(
                        client, links, kind="smoke", project="agt_one",
                        bench_id="bm_one", checkpoint_id=launch.SOURCE_CHECKPOINT_ID,
                        training_id=launch.SOURCE_TRAINING_ID)
            self.assertEqual(cloud.call_count, 1)
            self.assertEqual(cloud.call_args.kwargs["options"], launch.SMOKE_INFERENCE)
            self.assertEqual(cloud.call_args.kwargs["options"]["val_num_tasks"], 4)
            self.assertEqual(len(launch.read_state()["operations"]), 1)

    def test_broader_diagnostics_fail_closed_before_calibration(self) -> None:
        args = launch.parser().parse_args(["diagnose", "--all"])
        with patch.object(launch, "uploaded_spec", return_value="bm_one"), \
             patch.object(launch, "cost_gate", side_effect=RuntimeError(
                 "smoke not audited")), \
             patch.object(launch, "start_task_diagnostic") as submitted:
            with self.assertRaisesRegex(RuntimeError, "smoke not audited"):
                launch.do_diagnose(Obj(), args, "agt_one", "digest")
        submitted.assert_not_called()

    def test_frozen_deployment_identity_is_pinned(self) -> None:
        deployment = Obj(deployment_id=launch.STEP49_DEPLOYMENT_ID,
                         agent_id="agt_one",
                         checkpoint_id=launch.SOURCE_CHECKPOINT_ID,
                         base_model_slug=launch.MODEL, role="test",
                         status="DEPLOYED", test_model_slug="test-step49")
        client = Obj(deployments=Obj(retrieve=lambda *_: deployment))
        self.assertIs(launch.verify_deployment(client, "agt_one"), deployment)
        deployment.checkpoint_id = "cpt_wrong"
        with self.assertRaisesRegex(RuntimeError, "differs"):
            launch.verify_deployment(client, "agt_one")

    def test_four_task_native_audit_rejects_non_env_done(self) -> None:
        count = launch.SMOKE_TASKS
        tasks = [Obj(task_id=f"task_{index}", split="test",
                     label=f"decision-v11-test-{index:06d}",
                     run_command=launch.task_spec(index, "test").run_command,
                     env_vars={launch.SECRET_NAME: "redacted-secret-ref"},
                     runtime_id="rt_one") for index in range(75)]
        rewards = [Obj(task_id=f"task_{index}", trajectory_id=f"traj_{index}",
                       reward=0.0) for index in range(count)]
        reason = {"value": "ENV_DONE"}

        def trajectory(tid: str, **_kwargs):
            index = int(tid.removeprefix("traj_"))
            state = load_pilot_state(index, "test")
            summary = {
                "task_id": index, "split": "test", "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "actor_seat": state["turn"], "schema_valid": False,
                "termination_reason": "ENV_DONE", "reward": 0.0,
                "winner": 1 - state["turn"], "first_event": None,
                "followup_shots": 0, "continuation_outcome": 0.0,
                "continuation_ending": "invalid_actor_shot",
                "reward_details": {"kind": "invalid_action"},
                "invalid_action": "bad JSON", "followup_invalid_action": None,
                "frozen_usage": {"calls": 0, "usage_reported_calls": 0,
                                 "prompt_tokens_when_reported": 0,
                                 "completion_tokens_when_reported": 0,
                                 "elapsed_seconds": 0.0},
                "frozen_invalid_forfeits": 0, "continuation_cap_reached": False,
            }
            component = Obj(name=launch.REWARD_COMPONENT, value=0.0,
                            weight=1.0, scaled_value=0.0,
                            explanation=json.dumps(summary))
            return Obj(status="completed", termination_reason=reason["value"],
                       task_id=f"task_{index}", reward=0.0,
                       reward_components=[component])

        run = Obj(status="completed", agent_id="agt_one", bench_id="bm_one",
                  base_model_slug=launch.MODEL,
                  parent_checkpoint_id=launch.SOURCE_CHECKPOINT_ID,
                  reward_mean=0.0, total_rollouts=count,
                  task_selection=Obj(split="test", selected_task_count=count,
                                     available_task_count=75),
                  options=Obj(**launch.SMOKE_INFERENCE))
        live = Obj(scored_rollouts=count, failed_rollouts=0,
                   cancelled_rollouts=0, running_rollouts=0,
                   waiting_rollouts=0, awaiting_result_rollouts=0)
        progress = Obj(total_rollouts=count, remaining_rollouts=0, live=live)
        client = Obj(
            evals=Obj(runs=Obj(retrieve=lambda *_: run,
                                progress=lambda *_: progress),
                      rewards=Obj(list_trajectory_rewards=lambda *_args, **_kwargs:
                                  rewards)),
            specs=Obj(retrieve=lambda *_: Obj(name=launch.SPEC_NAME),
                      tasks=Obj(list=lambda *_args, **_kwargs: tasks)),
            trajectories=Obj(retrieve=trajectory),
        )
        audit = launch.audit_evaluation(
            client, run_id="evr_smoke", project="agt_one", bench_id="bm_one",
            checkpoint_id=launch.SOURCE_CHECKPOINT_ID, expected_count=count)
        self.assertEqual((audit["count"], audit["invalid_actions"]), (4, 4))
        reason["value"] = "TRUNCATION"
        with self.assertRaisesRegex(RuntimeError, "native ENV_DONE"):
            launch.audit_evaluation(
                client, run_id="evr_smoke", project="agt_one", bench_id="bm_one",
                checkpoint_id=launch.SOURCE_CHECKPOINT_ID, expected_count=count)

    def test_live_cost_gate_uses_posted_cost_and_frozen_tokens(self) -> None:
        smoke = {
            "run_id": "evr_smoke", "frozen_calls": 20,
            "frozen_usage_reported_calls": 20,
            "frozen_prompt_tokens_when_reported": 20000,
            "frozen_completion_tokens_when_reported": 4000,
        }
        client = Obj(evals=Obj(list_models=lambda: Obj(items=[Obj(
            base_model_slug=launch.MODEL,
            pricing=Obj(input=0.2, output=0.6))])))
        with patch.object(launch, "require_smoke", return_value=smoke), \
             patch.object(launch, "posted_costs", return_value=(500.0, {
                 "evr_smoke": 0.05})):
            report = launch.cost_gate(client, project="agt_one",
                                      bench_id="bm_one", digest="digest")
        self.assertGreater(report["arithmetic_headroom_usd"], 0)
        self.assertEqual(report["frozen_calls"], 20)
        with patch.object(launch, "require_smoke", return_value=smoke), \
             patch.object(launch, "posted_costs", return_value=(700.0, {
                 "evr_smoke": 0.05})):
            with self.assertRaisesRegex(RuntimeError, "Cost gate failed"):
                launch.cost_gate(client, project="agt_one",
                                 bench_id="bm_one", digest="digest")
        smoke["frozen_usage_reported_calls"] = 19
        with patch.object(launch, "require_smoke", return_value=smoke), \
             patch.object(launch, "posted_costs", return_value=(500.0, {
                 "evr_smoke": 0.05})):
            with self.assertRaisesRegex(RuntimeError, "complete frozen"):
                launch.cost_gate(client, project="agt_one",
                                 bench_id="bm_one", digest="digest")


if __name__ == "__main__":
    unittest.main()
