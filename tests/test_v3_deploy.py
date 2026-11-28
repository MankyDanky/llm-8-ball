"""Safety and idempotency checks for v3 test deployments; no network calls."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Record
from unittest.mock import Mock, patch

import physics_v3_deploy as target


def fixture():
    checkpoint = Record(checkpoint_id="cpt_1", training_run_id="trn_1",
                        step_index=100, is_deployable=True,
                        base_model_slug="Qwen/Qwen3.5-4B")
    training = Record(status="succeeded", bench_id="bm_v3", agent_id="agt_1",
                      base_model_slug=checkpoint.base_model_slug)
    selection = Record(split="test", available_task_count=300,
                       selected_task_count=300)
    evaluation = Record(status="completed", bench_id="bm_v3", agent_id="agt_1",
                        deployment_id=None, training_run_id="trn_1", step=100,
                        base_model_slug=checkpoint.base_model_slug,
                        parent_checkpoint_id="cpt_1", task_selection=selection,
                        total_rollouts=300, reward_mean=0.49)
    progress = Record(status="completed", total_rollouts=300, remaining_rollouts=0,
                      terminal_rollouts=300,
                      live=Record(scored_rollouts=300, failed_rollouts=0,
                                  cancelled_rollouts=0))
    rewards = [Record(trajectory_id=f"tid_{i}", task_id=f"task_{i}", reward=0.5)
               for i in range(300)]
    trace = Record(termination_reason="ENV_DONE",
                   reward_components=[Record(name="v3_shot_reward", value=0.5)])
    client = Record(
        rl=Record(runs=Record(retrieve=Mock(return_value=training)),
                  checkpoints=Record(list=Mock(return_value=checkpoints(checkpoint)),
                                     retrieve=Mock(return_value=checkpoint))),
        evals=Record(runs=Record(retrieve=Mock(return_value=evaluation),
                                progress=Mock(return_value=progress)),
                     rewards=Record(list_trajectory_rewards=Mock(return_value=rewards))),
        trajectories=Record(retrieve=Mock(return_value=trace)),
        deployments=Record(create=Mock(return_value=Record(deployment_id="dpy_1")),
                           retrieve=Mock()),
    )
    return client, training, evaluation, progress, rewards, checkpoint


def checkpoints(checkpoint):
    return [checkpoint]


class DeployGateTests(unittest.TestCase):
    def test_exact_300_task_eval_with_native_rewards_passes(self):
        client, *_ = fixture()
        with patch.object(target, "read_state", return_value={"specs": {"hash": "bm_v3"}}):
            result = target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)
        self.assertEqual((result.checkpoint_id, result.step_index, result.reward_mean),
                         ("cpt_1", 100, 0.49))
        self.assertEqual(client.trajectories.retrieve.call_count, 300)

    def test_evaluated_committed_checkpoint_can_deploy_while_training_continues(self):
        client, training, *_ = fixture()
        training.status = "running"
        with patch.object(target, "read_state", return_value={"specs": {"hash": "bm_v3"}}):
            result = target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)
        self.assertEqual(result.checkpoint_id, "cpt_1")

    def test_failed_training_run_cannot_deploy(self):
        client, training, *_ = fixture()
        training.status = "failed"
        with patch.object(target, "read_state", return_value={"specs": {"hash": "bm_v3"}}):
            with self.assertRaisesRegex(RuntimeError, "not running or succeeded"):
                target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)

    def test_accepts_locally_recorded_v4_spec_with_same_full_test_contract(self):
        client, training, evaluation, *_ = fixture()
        training.bench_id = evaluation.bench_id = "bm_v4"
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "v4-state.json"
            state.write_text('{"specs":{"v4_digest":"bm_v4"}}')
            with patch.object(target, "V4_STATE", state), \
                 patch.object(target, "read_state", return_value={"specs": {"v3_digest": "bm_v3"}}):
                result = target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)
        self.assertEqual(result.bench_id, "bm_v4")

    def test_rejects_partial_or_failed_evaluation(self):
        for change, expected in (
            (lambda e, p, r: setattr(e.task_selection, "selected_task_count", 299),
             "all 300"),
            (lambda e, p, r: setattr(p.live, "failed_rollouts", 1),
             "zero failures"),
            (lambda e, p, r: r.pop(), "299 reward records"),
            (lambda e, p, r: setattr(e, "parent_checkpoint_id", "cpt_other"),
             "not unique"),
        ):
            with self.subTest(expected=expected):
                client, _, evaluation, progress, rewards, _ = fixture()
                change(evaluation, progress, rewards)
                with patch.object(target, "read_state", return_value={"specs": {"hash": "bm_v3"}}):
                    with self.assertRaisesRegex(RuntimeError, expected):
                        target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)

    def test_rejects_missing_native_reward_even_if_scored(self):
        client, *_ = fixture()
        client.trajectories.retrieve.return_value.reward_components = []
        with patch.object(target, "read_state", return_value={"specs": {"hash": "bm_v3"}}):
            with self.assertRaisesRegex(RuntimeError, "v3 reward components"):
                target.verify_checkpoint(client, "trn_1", "evr_1", workers=1)

    def test_test_deployment_is_stable_and_never_promoted(self):
        client, *_ = fixture()
        links = Record(deployment=lambda deployment_id: "https://example.test/" + deployment_id)
        verified = target.VerifiedCheckpoint("trn_1", "evr_1", "bm_v3", "cpt_1",
                                             100, "Qwen/Qwen3.5-4B", 0.49)
        slug = target._test_slug(verified)
        client.deployments.retrieve.return_value = Record(
            deployment_id="dpy_1", status="DEPLOYED", checkpoint_id="cpt_1",
            checkpoint_step=100, base_model_slug="Qwen/Qwen3.5-4B",
            test_model_slug=slug, role="test", is_active=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(target, "STATE", Path(directory) / "deploy.json"):
                self.assertEqual(target.deploy(client, links, verified), "dpy_1")
                self.assertEqual(target.deploy(client, links, verified), "dpy_1")
                saved = target._read_deploy_state()
        self.assertEqual(client.deployments.create.call_count, 1)
        self.assertEqual(len(saved["deployments"]), 1)
        args = client.deployments.create.call_args.kwargs
        self.assertEqual(args["checkpoint_id"], "cpt_1")
        self.assertEqual(args["test_model_slug"], slug)
        self.assertTrue(args["idempotency_key"])


if __name__ == "__main__":
    unittest.main()
