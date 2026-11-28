"""Offline managed-spec, trajectory, and strict-audit tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

from decision_probe_calibrate import inference, summarize
from decision_probe_calibration.packaging import stage_runtime
from decision_probe_calibration.spec import (PROTOCOL_ID, build_spec,
                                             spec_name)


STAGED_CHECK = r'''
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import load_pilot_state
from decision_v10.opponent import GuardedSearchOpponent
from decision_probe_calibration.audit import audit_case
from decision_probe_calibration.harness import REWARD_NAME, run
from league_v4.opponents import Reply
from physics_v2.engine import simulate

assert simulate.__module__ == "physics_v8.guard"
state = load_pilot_state(0, "test")
first = GuardedSearchOpponent(24)(state, "")
second = "{bad json"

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
        raw = [first, second, first][index]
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
with patch("decision_probe_calibration.harness.Client", return_value=client), \
     patch("decision_probe_calibration.harness.MeteredFrozenOpponent", FakeFrozen), \
     patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "offline-fake"}):
    run(0, 0, split="test")
assert len(completions.messages) == 3
assert trajectories.completed == [("actor-1", "ENV_DONE")]
assert len(trajectories.rewards) == 1
assert trajectories.rewards[0][1]["name"] == REWARD_NAME
explanation = json.loads(trajectories.rewards[0][1]["explanation"])
assert explanation["protocol_id"] == "two-probe-guarded-physics-only-v2"
assert explanation["first_probe_full_game_reused"] is True
assert FakeFrozen.latest.calls == 1
assert FakeFrozen.latest.closed is True
reward = trajectories.rewards[0][1]["value"]
component = SimpleNamespace(name=REWARD_NAME, value=reward, weight=1.0,
                            scaled_value=reward,
                            explanation=json.dumps(explanation))
actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                        task_id=None, num_steps=3, reward=reward,
                        reward_components=[component],
                        steps=[SimpleNamespace(messages=m)
                               for m in completions.messages])
frozen = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                         num_steps=1)
item = SimpleNamespace(trajectory_id="actor-1", task_id="remote-task-1",
                       reward=reward)
audited = audit_case(item, actor, frozen, state=state,
                     state_id=0, repeat_id=0)
assert audited["first_probe_full_game_reused"] is True
assert audited["frozen_calls"] == 1
assert audited["actor_usage_reported_calls"] == 3

actor.steps[-1].messages[-1].content = "{bad json"
try:
    audit_case(item, actor, frozen, state=state, state_id=0, repeat_id=0)
except RuntimeError:
    pass
else:
    raise AssertionError("Tampered native third turn was accepted")
print("managed-probe-native-audit-pass")
'''


class ManagedProbeCalibrationTests(unittest.TestCase):
    def test_exact_15x2_and_15x8_manifests(self) -> None:
        self.assertEqual(PROTOCOL_ID, "two-probe-guarded-physics-only-v2")
        for repeats, expected in ((2, 45), (8, 135)):
            with self.subTest(repeats=repeats):
                spec = build_spec(repeats=repeats)
                self.assertEqual(spec.name, spec_name(repeats))
                self.assertEqual(len(spec.tasks), expected)
                self.assertEqual(len({task.name for task in spec.tasks}), expected)
                self.assertEqual(inference(repeats)["val_num_tasks"], 15 * repeats)
                self.assertEqual(inference(repeats)["temperature"], 1.0)
        with self.assertRaises(ValueError):
            build_spec(repeats=3)

    def test_material_span_uses_distinct_valid_actions(self) -> None:
        rows = []
        for state_id in range(15):
            for repeat_id in range(2):
                rows.append({
                    "state_id": state_id, "repeat_id": repeat_id,
                    "scenario": f"scenario-{state_id}",
                    "final_valid": True,
                    "final_action_sha256": f"action-{repeat_id}" if state_id == 0 else "same",
                    "final_reward": 0.03 if state_id == 0 and repeat_id == 1 else 0.0,
                    "first_probe_reward": 0.0,
                    "probe_valid": [True, True],
                    "first_probe_full_game_reused": False,
                    "actor_move_elapsed_seconds": 1.0,
                    "actor_call_latencies_seconds": [0.2, 0.2, 0.2],
                    "frozen_elapsed_seconds": 1.0,
                    "wall_elapsed_seconds": 2.0,
                    "actor_usage_reported_calls": 3,
                    "frozen_calls": 2,
                    "frozen_usage_reported_calls": 2,
                    "actor_prompt_tokens_when_reported": 100,
                    "actor_completion_tokens_when_reported": 20,
                    "frozen_prompt_tokens_when_reported": 100,
                    "frozen_completion_tokens_when_reported": 20,
                })
        summary = summarize(rows, repeats=2)
        self.assertEqual(summary["completed_native_env_done_rollouts"], 30)
        self.assertEqual(summary["states_with_material_valid_action_variation"], 1)
        self.assertTrue(summary["deployment_token_usage_complete"])
        self.assertFalse(summary["gate"]["material_states_at_least_8_of_15"])
        self.assertTrue(summary["gate"]["mean_final_exceeds_first_probe"])
        rows[1]["final_action_sha256"] = "same"
        rows[0]["final_action_sha256"] = "same"
        self.assertEqual(summarize(rows, repeats=2)[
            "states_with_material_valid_action_variation"], 0)

    def test_staged_managed_harness_and_native_audit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-managed-probe-test-") as directory:
            root = stage_runtime(directory)
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                                "NUMBA_CPU_NAME": "generic",
                                "NUMBA_CACHE_DIR": str(root / ".numba_cache")}
            result = subprocess.run(
                [sys.executable, "-c", STAGED_CHECK], cwd=root, env=env,
                text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "managed-probe-native-audit-pass")


if __name__ == "__main__":
    unittest.main()
