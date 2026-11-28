"""Offline spend-gate checks for the read-only strategic-shot auditor."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import physics_v9_audit as audit


def fake_reward(index: int, *, kind: str = "called_pot", reward: float = 0.84):
    item = Obj(task_id=f"task_{index}", trajectory_id=f"traj_{index}", reward=reward)
    explanation = {
        "schema_valid": True, "intent": "pot", "reward_kind": kind,
        "reward_v3": 0.78, "successor_opportunity": 0.4,
        "reward_v6": reward,
    }
    trajectory = Obj(
        status="completed", termination_reason="ENV_DONE",
        task_id=item.task_id, reward=reward,
        reward_components=[Obj(
            name=audit.REWARD_COMPONENT, value=reward, scaled_value=reward,
            weight=1, explanation=json.dumps(explanation),
        )],
    )
    return item, trajectory


class PhysicsV9AuditTests(unittest.TestCase):
    def test_native_grade_requires_env_done_and_reward_formula(self):
        item, trajectory = fake_reward(0)
        client = Obj(trajectories=Obj(retrieve=lambda *_args, **_kwargs: trajectory))
        identity = {"index": 0, "scenario": "broad_open", "rack_seed": 11,
                    "state_sha256": "sha0"}
        self.assertEqual(audit.audit_reward(client, item, identity)["reward"], 0.84)
        trajectory.termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "ENV_DONE"):
            audit.audit_reward(client, item, identity)
        trajectory.termination_reason = "ENV_DONE"
        trajectory.reward_components[0].explanation = json.dumps({
            "schema_valid": True, "intent": "pot", "reward_kind": "called_pot",
            "reward_v3": 0.78, "successor_opportunity": 0.4,
            "reward_v6": 0.85,
        })
        with self.assertRaisesRegex(ValueError, "formula"):
            audit.audit_reward(client, item, identity)

    def test_native_invalid_action_is_zero_scored_outcome(self):
        item, trajectory = fake_reward(0, reward=0.0)
        trajectory.reward_components[0].explanation = json.dumps({
            "invalid_action": "Missing physical field(s): angle_deg",
            "schema_valid": False,
        })
        client = Obj(trajectories=Obj(retrieve=lambda *_args, **_kwargs: trajectory))
        identity = {"index": 0, "scenario": "broad_open", "rack_seed": 11,
                    "state_sha256": "sha0"}
        graded = audit.audit_reward(client, item, identity)
        self.assertEqual((graded["reward"], graded["reward_kind"]),
                         (0.0, "invalid_action"))
        item.reward = trajectory.reward = trajectory.reward_components[0].value = 0.1
        trajectory.reward_components[0].scaled_value = 0.1
        with self.assertRaisesRegex(ValueError, "invalid-action"):
            audit.audit_reward(client, item, identity)

    def test_remote_manifest_must_cover_exact_1200_test_tasks(self):
        items = [Obj(task_id=f"task_{i}", label=f"v9-shot-test-{i:06d}",
                     split="test", runtime_id="rte_one",
                     run_command=(f"python -u -m physics_v6.harness --task-id {i} "
                                  "--split test")) for i in range(audit.TEST_COUNT)]
        client = Obj(specs=Obj(retrieve=lambda _: Obj(name=audit.SPEC_NAME),
                              tasks=Obj(list=lambda *_args, **_kwargs: items)))
        mapping, runtime = audit.task_map(client, "bm_one")
        self.assertEqual(len(mapping), 1200)
        self.assertEqual(runtime, "rte_one")
        items.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.task_map(client, "bm_one")

    def test_run_gate_checks_identity_all_tasks_and_native_grades(self):
        samples = [fake_reward(i) for i in range(4)]
        items = [item for item, _ in samples]
        trajectories = {item.trajectory_id: trajectory for item, trajectory in samples}
        mapping = {item.task_id: {"index": i, "scenario": "broad_open" if i < 2
                                  else "hard_cut", "rack_seed": 10 + i // 2,
                                  "state_sha256": f"sha{i}"}
                   for i, item in enumerate(items)}
        run = Obj(status="completed", reward_mean=0.84, agent_id="agt_one",
                  bench_id="bm_one", base_model_slug=audit.DEFAULT_MODEL,
                  parent_checkpoint_id="cpt_one", total_rollouts=4,
                  task_selection=Obj(split="test", selected_task_count=4,
                                     available_task_count=4),
                  options=Obj(**audit.INFERENCE))
        live = Obj(scored_rollouts=4, failed_rollouts=0, cancelled_rollouts=0,
                   running_rollouts=0, waiting_rollouts=0,
                   awaiting_result_rollouts=0, final_reward_mean=0.84)
        progress = Obj(total_rollouts=4, remaining_rollouts=0, live=live)
        client = Obj(
            evals=Obj(runs=Obj(retrieve=lambda _: run, progress=lambda _: progress),
                      rewards=Obj(list_trajectory_rewards=lambda *_args, **_kwargs: items)),
            trajectories=Obj(retrieve=lambda tid, **_kwargs: trajectories[tid]),
            rl=Obj(runs=Obj(retrieve=lambda _: Obj(
                agent_id="agt_one", base_model_slug=audit.DEFAULT_MODEL)),
                checkpoints=Obj(list=lambda _: [Obj(
                    checkpoint_id="cpt_one", training_run_id="trn_one",
                    base_model_slug=audit.DEFAULT_MODEL, is_deployable=True)])),
        )
        with (patch.object(audit, "TEST_COUNT", 4),
              patch.object(audit, "TEST_TARGETS", {"broad_open": 2, "hard_cut": 2}),
              patch.object(audit, "task_map", return_value=(mapping, "rte_one"))):
            selected = audit.read_run(
                client, "evr_one", expected_bench_id="bm_one",
                expected_checkpoint_id="cpt_one", expected_project_id="agt_one",
                expected_source_training_id="trn_one",
                workers=1, bootstrap_samples=100,
            )
            self.assertEqual(selected.summary["shots"], 4)
            client.rl.checkpoints.list = lambda _: []
            with self.assertRaisesRegex(ValueError, "source run"):
                audit.read_run(client, "evr_one", expected_bench_id="bm_one",
                               expected_checkpoint_id="cpt_one",
                               expected_project_id="agt_one",
                               expected_source_training_id="trn_one", workers=1)
            client.rl.checkpoints.list = lambda _: [Obj(
                checkpoint_id="cpt_one", training_run_id="trn_one",
                base_model_slug=audit.DEFAULT_MODEL, is_deployable=True)]
            run.parent_checkpoint_id = "cpt_wrong"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                audit.read_run(client, "evr_one", expected_bench_id="bm_one",
                               expected_checkpoint_id="cpt_one",
                               expected_project_id="agt_one", workers=1)
            run.parent_checkpoint_id = "cpt_one"
            items[3] = Obj(task_id="task_2", trajectory_id="traj_3", reward=0.84)
            with self.assertRaisesRegex(ValueError, "native task rewards"):
                audit.read_run(client, "evr_one", expected_bench_id="bm_one",
                               expected_checkpoint_id="cpt_one",
                               expected_project_id="agt_one", workers=1)

    def test_paired_comparison_uses_rack_clusters_and_exact_state_ids(self):
        def shot_run(label: str, rewards: list[float]):
            rows = {i: {"index": i, "task_id": f"task_{i}",
                        "scenario": "broad_open", "rack_seed": 0 if i < 3 else 1,
                        "state_sha256": f"sha{i}", "reward": reward,
                        "reward_kind": "called_pot"}
                    for i, reward in enumerate(rewards)}
            return audit.ShotRun(label, "bm_one", "agt_one", f"cpt_{label}",
                                 audit.DEFAULT_MODEL, ("off", 0.0), "rte_one",
                                 rows, {"mean_reward": sum(rewards) / 4})
        baseline = shot_run("before", [0.1, 0.1, 0.1, 0.1])
        candidate = shot_run("after", [0.1, 0.1, 0.1, 0.9])
        with (patch.object(audit, "TEST_COUNT", 4),
              patch.object(audit, "TEST_TARGETS", {"broad_open": 4})):
            result = audit.compare_runs(baseline, candidate, bootstrap_samples=100)
            self.assertEqual(result["candidate_minus_baseline_reward"], 0.2)
            self.assertEqual(result["paired_racks"], 2)
            candidate.rows[3]["state_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "changed"):
                audit.compare_runs(baseline, candidate, bootstrap_samples=100)


if __name__ == "__main__":
    unittest.main()
