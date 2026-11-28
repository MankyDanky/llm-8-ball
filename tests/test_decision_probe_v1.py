"""Offline contract checks for the opt-in two-probe calibration runner."""

from __future__ import annotations

import json
import copy
import os
import subprocess
import sys
import tempfile
import unittest

from decision_probe_v1 import plan
from decision_v12.packaging import stage_runtime
from decision_v12.probe import _require_guard


STAGED_CHECK = r'''
import json
import copy
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from decision_v12.probe import ProbeSession
from decision_v12.probe_worker import run_one, summarize
from physics_v2.engine import simulate

assert simulate.__module__ == "physics_v8.guard"
state = load_pilot_state(0, "test")
original_balls = json.dumps(state["balls"], sort_keys=True)
first = GuardedSearchOpponent(24)(state, "")
second = "{bad json"
final = json.dumps({"intent":"safety","angle_deg":160.0,"power":0.22,
                    "side_spin":-0.2,"top_spin":0.15,"elevation_deg":4.0})
session = ProbeSession(state)
messages = session.initial_messages()
assert len(messages) == 2 and "Probe 1 of 2" in messages[1]["content"]
fb1 = session.probe(first)
assert fb1["schema_valid"] and fb1["probe"] == 1
assert fb1["original_state_sha256"] == state["state_sha256"]
assert fb1["first_hit"] == session.records[0].first_event["first_hit"]
assert fb1["called_pot"] and session.records[0].first_event["pocket_events"]
assert not ({"immediate_quality", "successor_opportunity", "quality_kind"} & fb1.keys())
assert fb1["successor_balls"] != state["balls"]
assert "Probe 2 of 2" in session.next_user_message(fb1)
fb2 = session.probe(second)
assert not fb2["schema_valid"] and fb2["probe"] == 2
assert "Final shot" in session.next_user_message(fb2)
failed_first = ProbeSession(state)
invalid_first_feedback = failed_first.probe("{bad json")
assert "materially different legal" in failed_first.next_user_message(invalid_first_feedback)
assert json.dumps(state["balls"], sort_keys=True) == original_balls
assert game_from_state(state).balls == state["balls"]
assert session.original.balls == state["balls"]
faulted = ProbeSession(state)
with patch("decision_v12.probe._play_parsed",
           side_effect=RuntimeError("guarded physics fault")):
    try:
        faulted.probe(first)
    except RuntimeError as exc:
        assert str(exc) == "guarded physics fault"
    else:
        raise AssertionError("Physics fault was misclassified as a shot result")
assert faulted.records == []
result = session.finalize(final, policy=lambda *_: "{bad json",
                          grade_first_probe=True)
assert result["final_raw"] == final and result["final_raw"] != first
assert json.loads(json.dumps(result["first_probe_counterfactual"]["first_event"])) == result["probes"][0]["first_event"]
assert result["final"]["first_event"]["action"]["side_spin"] == -0.2
assert result["final"]["first_event"]["action"]["top_spin"] == 0.15
assert result["final"]["first_event"]["action"]["elevation_deg"] == 4.0
assert len(result["final_event_sha256"]) == 64
assert len(result["probes"][0]["action_sha256"]) == 64
assert result["final_event_sha256"] != result["probes"][0]["event_sha256"]
assert json.dumps(state["balls"], sort_keys=True) == original_balls
try:
    session.probe(first)
except RuntimeError:
    pass
else:
    raise AssertionError("Finished session accepted another probe")

class FakeTrajectories:
    def __init__(self):
        self.created = 0
        self.completed = []
        self.rewards = []
    def create(self):
        self.created += 1
        return SimpleNamespace(tid=f"t{self.created}")
    def complete(self, tid, *, termination_reason):
        self.completed.append((tid, termination_reason))
    def log_reward(self, tid, **kwargs):
        self.rewards.append((tid, kwargs))

class FakeDeployments:
    def __init__(self):
        self.calls = []
    def create_chat_completion(self, deployment_id, **kwargs):
        self.calls.append((deployment_id, kwargs))
        if kwargs["x_trajectory_id"] == "t1":
            raw = [first, second, final][sum(
                call[1]["x_trajectory_id"] == "t1" for call in self.calls) - 1]
        else:
            raw = "{bad json"
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(content=raw))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))

client = SimpleNamespace(trajectories=FakeTrajectories(),
                         deployments=FakeDeployments())
deployment = SimpleNamespace(test_model_slug="local-scripted-model")
case = run_one(client, deployment, task_id=0, split="test")
assert case["actor_usage"]["calls"] == 3
assert case["frozen_usage"]["calls"] == 2
assert case["probes"][1]["feedback"]["schema_valid"] is False
assert len(client.deployments.calls) == 5
assert [call[1]["temperature"] for call in client.deployments.calls] == [
    1.0, 1.0, 1.0, 0.0, 0.0]
assert client.trajectories.completed == [("t2", "ENV_DONE"), ("t1", "ENV_DONE")]
assert client.trajectories.rewards[0][1]["value"] == case["final"]["reward"]
summary = summarize([case])
assert summary["final_env_done"] == 1
assert summary["p95_actor_move_elapsed_seconds"] is not None
assert summary["p95_actor_call_latency_seconds"] is not None
assert summary["p95_frozen_call_latency_seconds"] is not None
changed = copy.deepcopy(case)
changed["final"]["reward"] = case["final"]["reward"] + 0.03
changed["final_action_sha256"] = "f" * 64
assert summarize([case, changed])["states_with_material_final_span_0_02"] == 1
changed["final_action_sha256"] = case["final_action_sha256"]
assert summarize([case, changed])["states_with_material_final_span_0_02"] == 0
print("guarded-probe-scripted-pass")
'''


class ProbeProtocolTests(unittest.TestCase):
    def test_live_game_play_uses_guarded_physics(self) -> None:
        _require_guard()

    def test_plan_is_local_and_distinguishes_calibration_from_training(self) -> None:
        small = plan(states=1, repeats=1)
        self.assertEqual(small["actor_deployment_calls"], 3)
        self.assertEqual(small["calibration_frozen_games_per_rollout"], 2)
        self.assertEqual(small["nominal_calibration_frozen_calls"], 30)
        self.assertEqual(small["prospective_training_frozen_games_per_rollout"], 1)
        self.assertEqual(small["hard_max_calibration_frozen_calls"], 158)
        full = plan(states=15, repeats=8)
        self.assertEqual(full["rollouts"], 120)
        self.assertEqual(full["actor_deployment_calls"], 360)
        self.assertEqual(full["hard_max_calibration_frozen_calls"], 18960)
        with self.assertRaises(ValueError):
            plan(states=16, repeats=8)

    def test_staged_guarded_scripted_probe_loop_and_cloud_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-probe-test-") as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "decision_v12" / "probe.py").is_file())
            self.assertTrue((root / "decision_v12" / "probe_worker.py").is_file())
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                                "NUMBA_CPU_NAME": "generic",
                                "NUMBA_CACHE_DIR": str(root / ".numba_cache")}
            result = subprocess.run(
                [sys.executable, "-c", STAGED_CHECK], cwd=root, env=env,
                text=True, capture_output=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "guarded-probe-scripted-pass")


if __name__ == "__main__":
    unittest.main()
