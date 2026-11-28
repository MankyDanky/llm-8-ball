"""Offline native, identity, leak, and budget checks for hard-state screen."""

from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace

from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from search_guided_hard_v1.audit import audit_case, summarize
from search_guided_hard_v1.dataset import (STATES, audit_holdouts,
                                           load_selected_state,
                                           verify_selection)
from search_guided_hard_v1.spec import REPEATS, TASK_COUNT, build_spec
from search_guided_hard_v1.harness import run
from search_guided_v1.harness import REWARD_NAME, play_game
from search_guided_hard_v1_run import (FROZEN_MANIFEST_SHA256,
                                       FROZEN_RUNTIME_SHA256, budget_gate,
                                       local_identity, manifest_sha256,
                                       verify_spec)


class HardStateCalibrationTests(unittest.TestCase):
    def test_selection_and_stage_are_frozen_and_hash_disjoint(self) -> None:
        entries = verify_selection()
        self.assertEqual(len(entries), STATES)
        self.assertEqual(audit_holdouts()["selected_group_counts"],
                         {"open": 3, "solids": 6, "stripes": 6})
        self.assertTrue(audit_holdouts()["hash_disjoint"])
        self.assertEqual(local_identity(), (FROZEN_RUNTIME_SHA256,
                                            FROZEN_MANIFEST_SHA256))
        self.assertEqual(manifest_sha256(), FROZEN_MANIFEST_SHA256)
        for state_id in range(STATES):
            state = load_selected_state(state_id, "test")
            self.assertEqual(state["source_split"], "train")
            self.assertEqual(state["source_pilot_id"], entries[state_id]["pilot_id"])
            self.assertEqual(state["state_sha256"], entries[state_id]["state_sha256"])

    def test_distinct_repeat_tasks_and_invalid_identity(self) -> None:
        spec = build_spec()
        train = [task for task in spec.tasks if task.split == "train"]
        test = [task for task in spec.tasks if task.split == "test"]
        self.assertEqual((len(train), len(test)), (STATES, TASK_COUNT))
        self.assertEqual(len({task.name for task in test}), TASK_COUNT)
        self.assertEqual(len({task.run_command for task in test}), TASK_COUNT)
        for bad in ((-1, 0, "test"), (0, REPEATS, "test"),
                    (0, 1, "train")):
            with self.assertRaises(ValueError):
                run(*bad)

    @staticmethod
    def native_case() -> tuple[object, object]:
        state = load_selected_state(0, "test")
        policy = GuardedSearchOpponent(8)
        steps = []

        def reply(game, shot):
            raw = policy(game.task())
            steps.append(SimpleNamespace(messages=[
                SimpleNamespace(role="system", content=SYSTEM_PROMPT),
                SimpleNamespace(role="user", content=observation(game, shot)),
                SimpleNamespace(role="assistant", content=raw),
            ]))
            return raw, None

        reward, summary = play_game(state, reply)
        summary.update(hard_repeat_id=0, hard_source_split="train",
                       hard_source_pilot_id=state["source_pilot_id"],
                       hard_source_id=state["source_id"])
        item = SimpleNamespace(task_id="task-0-0", trajectory_id="tid-0-0",
                               reward=reward)
        component = SimpleNamespace(name=REWARD_NAME, value=reward,
                                    weight=1.0, scaled_value=reward,
                                    explanation=json.dumps(summary))
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id=item.task_id, reward=reward,
                                num_steps=len(steps), steps=steps,
                                reward_components=[component])
        return item, actor

    def test_native_replay_checks_playable_prompt_search_and_winner(self) -> None:
        item, actor = self.native_case()
        row = audit_case(item, actor, state_id=0, repeat_id=0)
        self.assertGreater(row["actor_calls"], 0)
        self.assertEqual(row["source_split"], "train")
        self.assertEqual(row["reward"], item.reward)
        broken = copy.deepcopy(actor)
        broken.steps[0].messages[1].content = "altered prompt"
        with self.assertRaises(RuntimeError):
            audit_case(item, broken, state_id=0, repeat_id=0)
        broken = copy.deepcopy(actor)
        summary = json.loads(broken.reward_components[0].explanation)
        summary["hard_source_pilot_id"] = -1
        broken.reward_components[0].explanation = json.dumps(summary)
        with self.assertRaises(RuntimeError):
            audit_case(item, broken, state_id=0, repeat_id=0)

    def test_screen_still_requires_eight_variable_states(self) -> None:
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

    def test_budget_reserves_prior_unposted_costs(self) -> None:
        self.assertTrue(budget_gate(482.29, 60.0)["passes_arithmetic"])
        with self.assertRaises(RuntimeError):
            budget_gate(650.0, 60.0)
        with self.assertRaises(ValueError):
            budget_gate(482.29, float("nan"))

    def test_remote_task_manifest_requires_exact_hash(self) -> None:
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
        client = SimpleNamespace(specs=remote)
        self.assertEqual(len(verify_spec(client, "project", "bench", "cloud-sha")),
                         TASK_COUNT)
        with self.assertRaises(RuntimeError):
            verify_spec(client, "project", "bench", "wrong-sha")
        tasks[16].run_command += " --altered"
        with self.assertRaises(RuntimeError):
            verify_spec(client, "project", "bench", "cloud-sha")


if __name__ == "__main__":
    unittest.main()
