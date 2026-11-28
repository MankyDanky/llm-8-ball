"""Offline gates for the capped, idempotent decision-v10 launcher."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import decision_v10_run as launch
from decision_v10.dataset import load_pilot_state, pilot_selection


def args(*values: str):
    return launch.parser().parse_args(["plan", *values])


class FrozenSelectionTests(unittest.TestCase):
    def test_seed_diversity_scenarios_and_seat_balance(self):
        selected = pilot_selection()
        self.assertEqual((len(selected["train"]), len(selected["test"])), (750, 75))
        expected_scenarios = [load_pilot_state(index, "test")["scenario"]
                              for index in range(15)]
        self.assertEqual(len(set(expected_scenarios)), 15)
        for split, cycles in (("train", 50), ("test", 5)):
            states = [load_pilot_state(index, split) for index in range(15 * cycles)]
            self.assertEqual(Counter(state["scenario"] for state in states),
                             Counter({scenario: cycles for scenario in expected_scenarios}))
            self.assertTrue(all(state["scenario"] == expected_scenarios[index % 15]
                                for index, state in enumerate(states)))
            self.assertTrue(all(state["id"] == index and
                                state["source_id"] == selected[split][index]
                                for index, state in enumerate(states)))
            self.assertEqual(len({state["rack_seed"] for state in states}), len(states))
            nonbreak = [state for state in states if state["scenario"] != "break"]
            if split == "train":
                self.assertEqual(Counter(state["turn"] for state in nonbreak),
                                 Counter({0: 350, 1: 350}))
            else:
                self.assertEqual(Counter(tuple(state["groups"]) for state in nonbreak),
                                 Counter({("solids", "stripes"): 30,
                                          ("stripes", "solids"): 30,
                                          ("open", "open"): 10}))
                by_scenario = defaultdict(Counter)
                for state in nonbreak:
                    by_scenario[state["scenario"]][state["turn"]] += 1
                self.assertTrue(all(sorted(counts.values()) == [2, 3]
                                    for counts in by_scenario.values()))


class LauncherTests(unittest.TestCase):
    def test_plan_is_offline_and_hard_cap(self):
        with patch.object(launch, "checked_client", side_effect=AssertionError(
            "plan must not touch Trajectory")):
            launch.main(["plan"])
        pilot = launch.train_options(args())
        self.assertEqual((pilot["num_steps"], pilot["batch_size"],
                          pilot["group_size"], pilot["val_num_tasks"],
                          pilot["max_concurrent_trajectories"]), (20, 4, 8, 75, 40))
        self.assertTrue(pilot["load_weights_only"])
        with self.assertRaisesRegex(ValueError, "hard-capped"):
            launch.train_options(args("--steps", "21"))
        with self.assertRaises(ValueError):
            launch.train_options(args("--steps", "0"))
        self.assertEqual(len(launch.DIAGNOSTIC_CASES), 30)
        for split in ("train", "test"):
            cases = [(s, i) for s, i in launch.DIAGNOSTIC_CASES if s == split]
            self.assertEqual(set(cases), {(split, i) for i in range(15)})
            self.assertEqual(len({load_pilot_state(i, split)["scenario"]
                                  for _, i in cases}), 15)

    def test_operation_state_is_separate_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "decision-state.json"
        ):
            request = {"kind": "train", "bench_id": "bm_one"}
            key_a, record_a = launch.reserve(request)
            key_b, record_b = launch.reserve(dict(reversed(list(request.items()))))
            self.assertEqual(key_a, key_b)
            self.assertEqual(record_a["idempotency_key"],
                             record_b["idempotency_key"])
            self.assertEqual(len(launch.read_state()["operations"]), 1)
            launch.update(key_a, run_id="trn_one")
            self.assertEqual(launch.read_state()["operations"][key_a]["run_id"],
                             "trn_one")

    def test_diagnostic_429_is_resumable_without_duplicate(self):
        class FakeRateLimit(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory, patch.object(
            launch, "STATE", Path(directory) / "state.json"
        ), patch.object(launch, "uploaded_spec", return_value="bm_one"), patch.object(
            launch, "stage_runtime", return_value=Path(directory)
        ), patch.object(launch, "runtime_digest", return_value="digest"), patch.object(
            launch, "RateLimitError", FakeRateLimit
        ):
            cloud = Mock(side_effect=FakeRateLimit("concurrency_limit_exceeded"))
            with patch.object(launch, "start_task_diagnostic", cloud):
                launch.do_diagnose(Obj(), Obj(all=False, split="train", task_id=0),
                                   "agt_one", "digest")
            records = list(launch.read_state()["operations"].values())
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["submitted"])
            cloud = Mock(return_value=Obj(benchmark_diagnostic_id="bmd_one"))
            with patch.object(launch, "start_task_diagnostic", cloud):
                launch.do_diagnose(Obj(), Obj(all=False, split="train", task_id=0),
                                   "agt_one", "digest")
                launch.do_diagnose(Obj(), Obj(all=False, split="train", task_id=0),
                                   "agt_one", "digest")
            self.assertEqual(cloud.call_count, 1)
            self.assertEqual(list(launch.read_state()["operations"].values())[0]
                             ["diagnostic_id"], "bmd_one")

    def test_full_native_baseline_audit_and_truncation_rejection(self):
        run = Obj(status="completed", agent_id="agt_one", bench_id="bm_one",
                  base_model_slug=launch.MODEL,
                  parent_checkpoint_id=launch.SOURCE_CHECKPOINT_ID,
                  reward_mean=0.0, total_rollouts=75,
                  task_selection=Obj(split="test", selected_task_count=75,
                                     available_task_count=75),
                  options=Obj(**launch.INFERENCE))
        live = Obj(scored_rollouts=75, failed_rollouts=0, cancelled_rollouts=0,
                   running_rollouts=0, waiting_rollouts=0,
                   awaiting_result_rollouts=0)
        progress = Obj(total_rollouts=75, remaining_rollouts=0, live=live)
        tasks = [Obj(task_id=f"task_{i}", split="test",
                     label=f"decision-v10-test-{i:06d}",
                     run_command=launch.task_spec(i, "test").run_command,
                     runtime_id="rt_one") for i in range(75)]
        rewards = [Obj(task_id=f"task_{i}", trajectory_id=f"traj_{i}",
                       reward=0.0) for i in range(75)]
        reason = {"value": "ENV_DONE"}

        def trajectory(trajectory_id: str, **_):
            index = int(trajectory_id.removeprefix("traj_"))
            state = load_pilot_state(index, "test")
            summary = {
                "task_id": index, "split": "test", "scenario": state["scenario"],
                "state_sha256": state["state_sha256"],
                "actor_seat": state["turn"], "schema_valid": False,
                "termination_reason": "ENV_DONE", "reward": 0.0,
                "winner": 1 - state["turn"], "first_event": None,
                "followup_shots": 0, "continuation_outcome": 0.0,
                "reward_details": {"kind": "invalid_action"},
                "invalid_action": "bad JSON",
            }
            component = Obj(name=launch.REWARD_COMPONENT, value=0.0,
                            weight=1.0, scaled_value=0.0,
                            explanation=json.dumps(summary))
            return Obj(status="completed", termination_reason=reason["value"],
                       task_id=f"task_{index}", reward=0.0,
                       reward_components=[component])

        client = Obj(
            evals=Obj(runs=Obj(retrieve=lambda _: run, progress=lambda _: progress),
                      rewards=Obj(list_trajectory_rewards=lambda *_args, **_kwargs:
                                  rewards)),
            specs=Obj(retrieve=lambda _: Obj(name=launch.SPEC_NAME),
                      tasks=Obj(list=lambda *_args, **_kwargs: tasks)),
            trajectories=Obj(retrieve=trajectory),
        )
        report = launch.audit_evaluation(client, run_id="evr_one",
                                         project="agt_one", bench_id="bm_one",
                                         checkpoint_id=launch.SOURCE_CHECKPOINT_ID)
        self.assertEqual((report["count"], report["invalid_actions"]), (75, 75))
        reason["value"] = "TRUNCATION"
        with self.assertRaisesRegex(RuntimeError, "native ENV_DONE"):
            launch.audit_evaluation(client, run_id="evr_one", project="agt_one",
                                    bench_id="bm_one",
                                    checkpoint_id=launch.SOURCE_CHECKPOINT_ID)

    def test_train_will_not_submit_without_complete_baseline(self):
        fake = Obj(rl=Obj(train=Mock()))
        with patch.object(launch, "source_checkpoint"), patch.object(
            launch, "require_diagnostics"
        ), patch.object(launch, "require_baseline", side_effect=RuntimeError(
            "Baseline incomplete")):
            with self.assertRaisesRegex(RuntimeError, "Baseline incomplete"):
                launch.do_train(fake, Obj(), args(), project="agt_one",
                                bench_id="bm_one", digest="digest")
        fake.rl.train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
