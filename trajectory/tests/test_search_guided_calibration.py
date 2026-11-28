"""Offline identity and strict native replay tests for search-guided calibration."""

from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import load_pilot_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from search_guided_v1.calibration_audit import audit_case, summarize
from search_guided_v1.calibration_spec import REPEATS, STATES, TASK_COUNT, build_spec
from search_guided_v1.harness import REWARD_NAME, play_game
from search_guided_v1_calibrate import (FROZEN_MANIFEST_SHA256,
                                        FROZEN_RUNTIME_SHA256, budget_gate,
                                        local_identity, manifest_sha256,
                                        verify_spec)


class SearchGuidedCalibrationTests(unittest.TestCase):
    def test_explicit_15x8_task_manifest_and_frozen_hashes(self) -> None:
        spec = build_spec()
        train = [task for task in spec.tasks if task.split == "train"]
        test = [task for task in spec.tasks if task.split == "test"]
        self.assertEqual((len(train), len(test)), (STATES, TASK_COUNT))
        self.assertEqual(len({task.name for task in test}), TASK_COUNT)
        self.assertEqual(len({task.run_command for task in test}), TASK_COUNT)
        self.assertEqual(manifest_sha256(), FROZEN_MANIFEST_SHA256)
        self.assertEqual(local_identity(), (FROZEN_RUNTIME_SHA256,
                                            FROZEN_MANIFEST_SHA256))

    @staticmethod
    def native_case() -> tuple[object, object]:
        state = load_pilot_state(0, "test")
        policy = GuardedSearchOpponent(8)
        messages = []

        def reply(game, shot):
            raw = policy(game.task())
            messages.append(SimpleNamespace(messages=[
                SimpleNamespace(role="system", content=SYSTEM_PROMPT),
                SimpleNamespace(role="user", content=observation(game, shot)),
                SimpleNamespace(role="assistant", content=raw),
            ]))
            return raw, None

        reward, summary = play_game(state, reply)
        summary["calibration_repeat_id"] = 0
        item = SimpleNamespace(task_id="task-0-0", trajectory_id="tid-0-0",
                               reward=reward)
        component = SimpleNamespace(name=REWARD_NAME, value=reward,
                                    weight=1.0, scaled_value=reward,
                                    explanation=json.dumps(summary))
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id=item.task_id, reward=reward,
                                num_steps=len(messages), steps=messages,
                                reward_components=[component])
        return item, actor

    def test_native_replay_verifies_actor_and_search_moves(self) -> None:
        item, actor = self.native_case()
        row = audit_case(item, actor, state_id=0, repeat_id=0)
        self.assertEqual(row["reward"], item.reward)
        self.assertGreater(row["shots"], 0)
        self.assertGreater(row["actor_calls"], 0)

    def test_native_replay_rejects_search_or_prompt_tampering(self) -> None:
        item, actor = self.native_case()
        broken = copy.deepcopy(actor)
        summary = json.loads(broken.reward_components[0].explanation)
        search_row = next(row for row in summary["history"]
                          if row["player"] != summary["actor_seat"])
        search_row["action"]["power"] = 0.01
        broken.reward_components[0].explanation = json.dumps(summary)
        with self.assertRaises(RuntimeError):
            audit_case(item, broken, state_id=0, repeat_id=0)
        broken = copy.deepcopy(actor)
        broken.steps[0].messages[1].content = "wrong observation"
        with self.assertRaises(RuntimeError):
            audit_case(item, broken, state_id=0, repeat_id=0)

    def test_diversity_gate_requires_valid_distinct_actions(self) -> None:
        cases = [dict(state_id=i, repeat_id=r, scenario=f"case-{i}",
                      reward=float(r % 2), invalid_actor=False,
                      first_valid_action_sha256=f"action-{r}",
                      actor_calls=1, search_calls=1,
                      actor_fouls=0, search_fouls=0)
                 for i in range(STATES) for r in range(REPEATS)]
        self.assertTrue(summarize(cases)["passes_training_screen"])
        for row in cases:
            if row["state_id"] >= 7:
                row["reward"] = 0.0
        self.assertFalse(summarize(cases)["passes_training_screen"])
        for row in cases:
            row["invalid_actor"] = True
        self.assertFalse(summarize(cases)["passes_training_screen"])

    def test_cost_gate_reserves_unposted_spend(self) -> None:
        with patch("search_guided_v1_calibrate.posted_costs",
                   return_value=(500.0, {})):
            result = budget_gate(SimpleNamespace())
        self.assertEqual(result["calibration_plus_diagnostics_planning_usd"], 60.0)
        self.assertTrue(result["passes"])
        with patch("search_guided_v1_calibrate.posted_costs",
                   return_value=(700.0, {})):
            with self.assertRaises(RuntimeError):
                budget_gate(SimpleNamespace())

    def test_uploaded_manifest_verifies_every_remote_task_and_runtime(self) -> None:
        spec = build_spec()
        tasks = [SimpleNamespace(
            label=task.name, split=task.split, task_id=f"task-{index}",
            runtime_id="runtime-one", build_status="ready",
            run_command=task.run_command, env_vars={},
            task_categories=[SimpleNamespace(label=tag) for tag in task.tags])
            for index, task in enumerate(spec.tasks)]
        remote = SimpleNamespace(
            retrieve=lambda bench_id: SimpleNamespace(
                name=spec.name, description=spec.description, agent_id="project"),
            retrieve_readiness=lambda bench_id: SimpleNamespace(ready=True),
            tasks=SimpleNamespace(list=lambda bench_id, limit: tasks),
            runtimes=SimpleNamespace(list=lambda bench_id: [SimpleNamespace(
                runtime_id="runtime-one", content_hash="cloud-sha")]),
        )
        mapping, cloud_hash = verify_spec(SimpleNamespace(specs=remote),
                                          "project", "bench")
        self.assertEqual(len(mapping), TASK_COUNT)
        self.assertEqual(cloud_hash, "cloud-sha")
        tasks[16].run_command += " --altered"
        with self.assertRaises(RuntimeError):
            verify_spec(SimpleNamespace(specs=remote), "project", "bench")


if __name__ == "__main__":
    unittest.main()
