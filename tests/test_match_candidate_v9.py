"""Local contract tests for the selected-candidate guarded direct matches."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import match_cloud_candidate_v9_run as candidate
from final_gate_v10.report import BASELINE_CHECKPOINT_ID
from match_cloud_v8_run import (FROZEN_SHA256, GAME_COUNT, MODELS, OPTIONS,
                                prepare_runtime)
from tests.test_match_v6_report import FakeClient as V6FakeClient


DEPLOYMENT_ID = "dpy_candidate123"
TRAINING_ID = "trn_candidate123"
CHECKPOINT_ID = "cpt_candidate123"
FINAL_BENCH = "bm_final123"
FINAL_DIGEST = "digest_final123"


def final_data() -> dict:
    frozen = {
        "training_id": TRAINING_ID, "checkpoint_id": CHECKPOINT_ID,
        "bench_id": FINAL_BENCH, "runtime_digest": FINAL_DIGEST,
    }
    operations = {}
    for role, checkpoint in (("baseline", BASELINE_CHECKPOINT_ID),
                             ("candidate", CHECKPOINT_ID)):
        request = candidate.evaluation_request(
            role=role, bench_id=FINAL_BENCH, project=candidate.PROJECT_ID,
            checkpoint_id=checkpoint, selected_checkpoint_id=CHECKPOINT_ID,
        )
        operations[candidate.final_request_key(request)] = {
            "request": request, "run_id": f"evr_{role}123",
        }
    return {"selection": frozen, "operations": operations}


def fake_match_client() -> V6FakeClient:
    client = V6FakeClient()
    client.specs.retrieve = lambda _id: Obj(name=candidate.SPEC_NAME)
    client.specs.tasks.list = lambda _id, **kw: ([] if kw.get("split") == "train"
                                                 else client.tasks)
    for task in client.tasks:
        task.label = task.label.replace("v6-league-prompt", "v9-guarded-candidate")
        task.env_vars["POOL_BOT_DEPLOYMENT_ID"] = DEPLOYMENT_ID
        task.env_vars[candidate.SECRET_NAME] = candidate.SecretRef(secret_ref=candidate.SECRET_NAME)
    for task, reward in zip(client.tasks, client.rewards):
        trace = client.trajectories_by_id[reward.trajectory_id]
        trace.status = "completed"
        trace.task_id = task.task_id
        trace.reward = reward.reward
    client.run.agent_id = candidate.PROJECT_ID
    client.run.deployment_id = None
    client.run.parent_checkpoint_id = None
    client.run.training_run_id = None
    client.run.total_rollouts = GAME_COUNT
    client.run.task_selection.available_task_count = GAME_COUNT
    client.progress.terminal_rollouts = GAME_COUNT
    client.progress.live.failed_rollouts = 0
    client.progress.live.cancelled_rollouts = 0
    client.progress.live.running_rollouts = 0
    client.progress.live.waiting_rollouts = 0
    client.progress.live.awaiting_result_rollouts = 0
    client.progress.live.final_reward_mean = 0.0
    return client


class CandidateV9Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.selected = candidate.selected_candidate(DEPLOYMENT_ID, data=final_data())

    def test_frozen_v8_runtime_and_versioned_paired_spec(self) -> None:
        self.assertEqual(prepare_runtime(), FROZEN_SHA256)
        spec = candidate.build_spec(DEPLOYMENT_ID)
        self.assertEqual(spec.name, candidate.SPEC_NAME)
        self.assertEqual(len(spec.tasks), GAME_COUNT)
        self.assertEqual(MODELS, candidate.MODELS)
        self.assertEqual(OPTIONS, candidate.OPTIONS)
        self.assertEqual({task.env_vars["POOL_BOT_DEPLOYMENT_ID"] for task in spec.tasks},
                         {DEPLOYMENT_ID})
        self.assertEqual(len({task.name for task in spec.tasks}), GAME_COUNT)
        self.assertTrue(all(task.run_command.startswith("python -u /app/harness.py --seed ")
                            for task in spec.tasks))
        self.assertNotEqual(candidate.SPEC_NAME, __import__("match_cloud_v8_run").SPEC_NAME)

    def test_selection_is_frozen_and_request_keys_are_idempotent(self) -> None:
        with self.assertRaisesRegex(ValueError, "differs"):
            candidate.selected_candidate(DEPLOYMENT_ID, checkpoint_id="cpt_other",
                                         data=final_data())
        with self.assertRaisesRegex(RuntimeError, "no preselected"):
            candidate.selected_candidate(DEPLOYMENT_ID, data={})
        self.assertEqual(candidate.request_key(self.selected, "upload"),
                         candidate.request_key(self.selected, "upload"))
        other = candidate.selected_candidate("dpy_other", data=final_data())
        self.assertNotEqual(candidate.request_key(self.selected, "upload"),
                            candidate.request_key(other, "upload"))
        self.assertNotEqual(candidate.request_key(self.selected, "eval/claude/bm_a"),
                            candidate.request_key(self.selected, "eval/gpt/bm_a"))

    def test_final_gate_requires_both_native_paired_runs(self) -> None:
        baseline = Obj(bench_id=FINAL_BENCH, checkpoint_id=BASELINE_CHECKPOINT_ID)
        improved = Obj(bench_id=FINAL_BENCH, checkpoint_id=CHECKPOINT_ID)
        with patch.object(candidate, "read_run", side_effect=[baseline, improved]) as read, \
             patch.object(candidate, "compare_runs", return_value={}) as compare:
            ids = candidate.require_final_gate(Obj(), self.selected, data=final_data())
        self.assertEqual(ids, {"baseline": "evr_baseline123", "candidate": "evr_candidate123"})
        self.assertEqual(read.call_count, 2)
        compare.assert_called_once_with(baseline, improved)
        missing = copy.deepcopy(final_data())
        missing["operations"].pop(next(iter(missing["operations"])))
        with self.assertRaisesRegex(RuntimeError, "no recorded"):
            candidate.require_final_gate(Obj(), self.selected, data=missing)

    def test_deployment_must_match_project_model_step_and_selected_checkpoint(self) -> None:
        checkpoint = Obj(checkpoint_id=CHECKPOINT_ID, training_run_id=TRAINING_ID,
                         base_model_slug=candidate.MODEL, step_index=70,
                         is_deployable=True)
        deployment = Obj(deployment_id=DEPLOYMENT_ID, agent_id=candidate.PROJECT_ID,
                         checkpoint_id=CHECKPOINT_ID, checkpoint_step=70,
                         base_model_slug=candidate.MODEL, role="test",
                         status="DEPLOYED", test_model_slug="eight-ball-candidate")
        client = Obj(rl=Obj(checkpoints=Obj(retrieve=lambda *args, **kw: checkpoint)),
                     deployments=Obj(retrieve=lambda _: deployment))
        with patch.object(candidate, "project_id", return_value=candidate.PROJECT_ID), \
             patch.object(candidate, "verified_checkpoint", return_value=checkpoint):
            self.assertIs(candidate.verify_deployment(client, self.selected), deployment)
            deployment.agent_id = "agt_wrong"
            with self.assertRaisesRegex(ValueError, "does not serve"):
                candidate.verify_deployment(client, self.selected)
            deployment.agent_id = candidate.PROJECT_ID
            deployment.checkpoint_step = 71
            with self.assertRaisesRegex(ValueError, "does not serve"):
                candidate.verify_deployment(client, self.selected)
            deployment.checkpoint_step = 70
            deployment.checkpoint_id = "cpt_other"
            with self.assertRaisesRegex(ValueError, "does not serve"):
                candidate.verify_deployment(client, self.selected)

    def test_native_report_checks_all_100_games_and_identity(self) -> None:
        client = fake_match_client()
        with patch.object(candidate, "verify_v8_spec", return_value="frozen-runtime-hash"):
            report = candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")
            self.assertEqual((report["games"], report["qwen_wins"], report["opponent_wins"]),
                             (100, 100, 0))
            self.assertEqual(report["checkpoint_id"], CHECKPOINT_ID)
            self.assertEqual(report["runtime_sha256"], FROZEN_SHA256)
            client.tasks[0].env_vars["POOL_BOT_DEPLOYMENT_ID"] = "dpy_wrong"
            with self.assertRaisesRegex(ValueError, "deployment"):
                candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")
            client.tasks[0].env_vars["POOL_BOT_DEPLOYMENT_ID"] = DEPLOYMENT_ID
            client.rewards[1].trajectory_id = client.rewards[0].trajectory_id
            with self.assertRaisesRegex(ValueError, "repeated"):
                candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")

    def test_failed_or_unguarded_runs_are_rejected(self) -> None:
        client = fake_match_client()
        client.progress.live.failed_rollouts = 1
        with self.assertRaisesRegex(ValueError, "cleanly scored"):
            candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")
        client.progress.live.failed_rollouts = 0
        client.trajectories_by_id["trajectory-0-0"].termination_reason = "TRUNCATION"
        with patch.object(candidate, "verify_v8_spec", return_value="frozen-runtime-hash"):
            with self.assertRaisesRegex(ValueError, "invalid native outcome"):
                candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")
        client.trajectories_by_id["trajectory-0-0"].termination_reason = "ENV_DONE"
        client.run.base_model_slug = "other/model"
        with self.assertRaisesRegex(ValueError, "complete expected"):
            candidate.report_eval(client, self.selected, "bm_test", "evr_test", "claude")

    def test_remote_runtime_must_equal_original_v8(self) -> None:
        client = fake_match_client()
        with patch.object(candidate, "verify_v8_spec", return_value="different-runtime"):
            with self.assertRaisesRegex(ValueError, "differs from the original"):
                candidate.verify_spec(client, "bm_test", DEPLOYMENT_ID)


if __name__ == "__main__":
    unittest.main()
