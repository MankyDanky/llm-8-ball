"""Offline two-probe pilot package, native audit, and hard budget checks."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import decision_probe_v2_train_run as launch
from decision_probe_v2_train.packaging import stage_runtime
from decision_probe_v2_train.spec import (DEV_COUNT, EXPLORATORY_COUNT,
                                          INDEPENDENT_COUNT, TRAIN_COUNT,
                                          build_spec, task_spec)
from decision_v10.dataset import load_pilot_state


STAGED_CHECK = r'''
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from decision_probe_v2_train.audit import audit_case
from decision_probe_v2_train.harness import REWARD_NAME, run
from decision_v10.dataset import load_pilot_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.opponents import Reply
from physics_v2.engine import simulate

assert simulate.__module__ == "physics_v8.guard"
state = load_pilot_state(15, "test")
first = GuardedSearchOpponent(24)(state, "")
raws = [first, "{bad json", first]

class FakeTrajectories:
    def __init__(self):
        self.created = 0
        self.completed = []
        self.rewards = []
    def create(self):
        self.created += 1
        return SimpleNamespace(tid=f"actor-{self.created}")
    def complete(self, tid, *, termination_reason):
        self.completed.append((tid, termination_reason))
    def log_reward(self, tid, **kwargs):
        self.rewards.append((tid, kwargs))

class FakeCompletions:
    def __init__(self):
        self.messages = []
    def create(self, **kwargs):
        index = len(self.messages)
        raw = raws[index]
        assert kwargs["model"] == "policy"
        assert kwargs["x_trajectory_id"] == "actor-1"
        messages = [SimpleNamespace(role=m["role"], content=m["content"])
                    for m in kwargs["messages"]]
        messages.append(SimpleNamespace(role="assistant", content=raw))
        self.messages.append(messages)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content=raw))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))

class FakeFrozen:
    latest = None
    def __init__(self, deployment_id, api_key):
        self.tid = "frozen-1"
        self.calls = 0
        self.closed = None
        FakeFrozen.latest = self
    def __call__(self, task, text):
        self.calls += 1
        return Reply("{bad json", "stop")
    def metrics(self):
        return {"calls": self.calls, "elapsed_seconds": 0.0,
                "usage_reported_calls": self.calls,
                "prompt_tokens_when_reported": self.calls * 100,
                "completion_tokens_when_reported": self.calls * 20}
    def close(self, *, success):
        self.closed = success

trajectories = FakeTrajectories()
completions = FakeCompletions()
client = SimpleNamespace(trajectories=trajectories,
                         chat=SimpleNamespace(completions=completions))
with patch("decision_probe_v2_train.harness.Client", return_value=client), \
     patch("decision_probe_v2_train.harness.MeteredFrozenOpponent", FakeFrozen), \
     patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "offline-fake"}):
    run(15, "test")
assert len(completions.messages) == 3
assert trajectories.completed == [("actor-1", "ENV_DONE")]
assert len(trajectories.rewards) == 1
assert trajectories.rewards[0][1]["name"] == REWARD_NAME
explanation = json.loads(trajectories.rewards[0][1]["explanation"])
assert explanation["first_probe_counterfactual"] is None
assert explanation["first_probe_full_game_reused"] is False
assert explanation["probe_count"] == 2
assert explanation["final"]["followup_shots"] == FakeFrozen.latest.calls
assert FakeFrozen.latest.closed is True
reward = trajectories.rewards[0][1]["value"]
component = SimpleNamespace(name=REWARD_NAME, value=reward, weight=1.0,
                            scaled_value=reward,
                            explanation=json.dumps(explanation))
actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                        task_id="remote-task-15", num_steps=3, reward=reward,
                        reward_components=[component],
                        steps=[SimpleNamespace(messages=m)
                               for m in completions.messages])
frozen = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                         num_steps=FakeFrozen.latest.calls)
item = SimpleNamespace(trajectory_id="actor-1", task_id="remote-task-15",
                       reward=reward)
audited = audit_case(item, actor, frozen, state=state,
                     task_id=15, split="test")
assert audited["frozen_calls"] == FakeFrozen.latest.calls
actor.steps[-1].messages[-1].content = "{bad json"
try:
    audit_case(item, actor, frozen, state=state, task_id=15, split="test")
except RuntimeError:
    pass
else:
    raise AssertionError("Tampered native final actor turn was accepted")
print("two-probe-one-final-native-pass")
'''


def _paired_rows(reward: float) -> list[dict]:
    return [{"task_id": index,
             "state_sha256": load_pilot_state(index, "test")["state_sha256"],
             "scenario": load_pilot_state(index, "test")["scenario"],
             "reward": reward, "final_valid": True}
            for index in range(DEV_COUNT)]


class TwoProbeTrainingTests(unittest.TestCase):
    def test_frozen_manifest_and_independent_selection(self) -> None:
        train = build_spec(purpose="train")
        evaluation = build_spec(purpose="eval")
        self.assertEqual(len(train.tasks), TRAIN_COUNT + EXPLORATORY_COUNT)
        self.assertEqual(len(evaluation.tasks), TRAIN_COUNT + DEV_COUNT)
        self.assertEqual([int(row.name[-6:]) for row in train.tasks
                          if row.split == "test"], list(range(EXPLORATORY_COUNT)))
        self.assertEqual([int(row.name[-6:]) for row in evaluation.tasks
                          if row.split == "test"], list(range(DEV_COUNT)))
        self.assertEqual(launch.TRAIN_OPTIONS["num_steps"], 5)
        self.assertEqual(launch.TRAIN_OPTIONS["group_size"], 4)
        self.assertEqual(launch.TRAIN_OPTIONS["val_num_tasks"], 15)
        self.assertEqual(launch.FUTURE_ROLLOUTS, 1297)
        self.assertEqual(launch.plan()["independent_test_ids"], [15, 74])
        with self.assertRaises(ValueError):
            build_spec(purpose="other")

    def test_staged_native_one_game_and_tamper_audit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-v2-training-test-") as directory:
            root = stage_runtime(directory)
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                                "NUMBA_CPU_NAME": "generic",
                                "NUMBA_CACHE_DIR": str(root / ".numba_cache")}
            result = subprocess.run([sys.executable, "-c", STAGED_CHECK],
                                    cwd=root, env=env, text=True,
                                    capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(),
                             "two-probe-one-final-native-pass")

    def test_paired_independent_gate(self) -> None:
        baseline = {"rows": _paired_rows(0.4)}
        candidate = {"rows": _paired_rows(0.5)}
        result = launch.paired_checkpoint_gate(baseline, candidate)
        self.assertTrue(result["passed"])
        self.assertEqual(result["games_per_checkpoint"], INDEPENDENT_COUNT)
        self.assertAlmostEqual(result["paired_mean_gain"], 0.1)
        candidate["rows"][15]["state_sha256"] = "wrong"
        with self.assertRaises(RuntimeError):
            launch.paired_checkpoint_gate(baseline, candidate)

    def test_cost_gate_uses_generated_history_and_reserve(self) -> None:
        historical = [168, 64, 64, 146, 231, 69]
        client = SimpleNamespace(rl=SimpleNamespace(runs=SimpleNamespace(
            list_step_summaries=lambda _: [SimpleNamespace(
                step=i, trajectory_count=count, completed_count=count,
                termination_reasons={"ENV_DONE": count})
                for i, count in enumerate(historical)])))
        report = {"summary": {"estimated_deployment_token_cost_usd": 0.5}}
        with patch.object(launch, "calibration_report", return_value=(report, "r8hash")), \
             patch.object(launch, "posted_costs", return_value=(480.0, {
                 launch.R8_RUN_ID: 0.2, launch.PRIOR_TRAINING_ID: 1.85})):
            result = launch.cost_gate(client, Path("missing-r8"), Path("missing-teacher"))
        self.assertTrue(result["passes"])
        self.assertEqual(result["train_rollout_allowance_1_5x"], 1113)
        self.assertIsNone(result["teacher_comparison_eval_id"])
        with patch.object(launch, "calibration_report", return_value=(report, "r8hash")), \
             patch.object(launch, "posted_costs", return_value=(700.0, {
                 launch.R8_RUN_ID: 0.2, launch.PRIOR_TRAINING_ID: 1.85})):
            with self.assertRaises(RuntimeError):
                launch.cost_gate(client, Path("missing-r8"), Path("missing-teacher"))

    def test_pilot_report_counts_native_rollouts_and_group_signal(self) -> None:
        count = 12
        summaries = [SimpleNamespace(
            step=step, trajectory_count=count, completed_count=count,
            termination_reasons={"ENV_DONE": count}, error_count=0,
            incomplete_count=0, correct_count=0, partial_count=count,
            incorrect_count=0, completed_groups=3, group_count=3,
            no_signal_groups=0, used_groups=2, discarded_groups=0,
            pending_groups=0) for step in range(5)]
        tasks = [SimpleNamespace(label=task_spec(index, "train").name,
                                 run_command=task_spec(index, "train").run_command,
                                 task_id=f"remote-{index}")
                 for index in range(TRAIN_COUNT)]
        actor = SimpleNamespace(task_id="remote-0", reward_components=[
            SimpleNamespace(explanation='{"frozen_trajectory_id":"frozen"}')])
        client = SimpleNamespace(
            rl=SimpleNamespace(
                runs=SimpleNamespace(
                    retrieve=lambda _: SimpleNamespace(
                        status="succeeded", agent_id="project", bench_id="bench",
                        base_model_slug=launch.MODEL,
                        parent_checkpoint_id=launch.SOURCE_CHECKPOINT_ID,
                        options=SimpleNamespace(**launch.TRAIN_OPTIONS)),
                    progress=lambda _: SimpleNamespace(
                        status="succeeded", completed_steps=5, total_steps=5),
                    list_step_summaries=lambda _: summaries,
                    list_step_metrics=lambda _: [SimpleNamespace(step=i)
                                                 for i in range(1, 6)]),
                rewards=SimpleNamespace(
                    list_held_out_rewards=lambda _: [SimpleNamespace(
                        step=step, round_completed=True,
                        expected_samples=15, completed_samples=15,
                        loaded_trajectories=15, failed_samples=0,
                        cancelled_samples=0, held_out_reward=0.5)
                        for step in (0, 5)],
                    list_trajectory_rewards=lambda _, step: [SimpleNamespace(
                        trajectory_id=f"traj-{step}-{i}", reward=0.5)
                        for i in range(count)])),
            specs=SimpleNamespace(tasks=SimpleNamespace(list=lambda *_a, **_k: tasks)),
            trajectories=SimpleNamespace(retrieve=lambda tid, **_kwargs:
                                         actor if tid != "frozen" else SimpleNamespace()))
        with patch.object(launch, "audit_case", return_value={}):
            result = launch.audit_pilot_training(client, "bench", "train-run",
                                                 project="project")
            self.assertEqual(result["attempted_rollouts"], 60)
            self.assertEqual(result["native_env_done_rollouts"], 60)
            self.assertEqual(result["group_signal"]["used_nonflat_groups"], 10)
            self.assertTrue(result["group_signal"]["passed"])
            for summary, used in zip(summaries, (3, 3, 2, 2, 0)):
                summary.used_groups = used
            self.assertTrue(launch.audit_pilot_training(
                client, "bench", "train-run", project="project")[
                    "group_signal"]["passed"])
            summaries.append(SimpleNamespace(step=5))
            with self.assertRaises(RuntimeError):
                launch.audit_pilot_training(client, "bench", "train-run",
                                            project="project")
            summaries.pop()
            summaries[0].used_groups = 0
            self.assertFalse(launch.audit_pilot_training(
                client, "bench", "train-run", project="project")[
                    "group_signal"]["passed"])
            summaries[0].termination_reasons = {"ERROR": count}
            with self.assertRaises(RuntimeError):
                launch.audit_pilot_training(client, "bench", "train-run",
                                            project="project")


if __name__ == "__main__":
    unittest.main()
