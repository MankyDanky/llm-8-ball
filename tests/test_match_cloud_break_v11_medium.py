"""Offline checks for the separate medium-reasoning comparison launcher."""

from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace as NS

from match_cloud_break_v11.openings import RACKS, SEED_BASE
from match_cloud_break_v11_medium import (
    BENCH_ID, GAME_COUNT, MEDIUM_OPTIONS, MODELS, OPTIONS, PROJECT_ID,
    SMOKE_OPTIONS, _smoke_summary, audit_run, check_local, compare_full,
    launch_key,
)
from tests.test_match_cloud_break_v11 import _invalid_first_shot_rows


class MediumBreakStudyTests(unittest.TestCase):
    def test_frozen_runtime_and_only_reasoning_differs_for_full(self) -> None:
        self.assertEqual(check_local()["full_games_per_model"], GAME_COUNT)
        self.assertEqual({k for k in MEDIUM_OPTIONS if MEDIUM_OPTIONS[k] != OPTIONS[k]},
                         {"reasoning_effort"})
        self.assertEqual(MEDIUM_OPTIONS["reasoning_effort"], "medium")
        self.assertEqual(SMOKE_OPTIONS["val_num_tasks"], 2)

    def test_idempotency_keys_distinguish_scope_and_model(self) -> None:
        keys = {launch_key(scope, model)
                for scope in ("smoke", "full") for model in ("claude", "gpt")}
        self.assertEqual(len(keys), 4)
        self.assertEqual(launch_key("full", "claude"), launch_key("full", "claude"))
        with self.assertRaises(ValueError):
            launch_key("other", "claude")

    def test_smoke_native_break_and_winner_checks(self) -> None:
        reward, summary = _invalid_first_shot_rows()[0]
        _smoke_summary(reward, summary)
        altered = copy.deepcopy(summary)
        altered["rack_geometry_sha256"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "frozen break"):
            _smoke_summary(reward, altered)
        with self.assertRaisesRegex(ValueError, "reward"):
            _smoke_summary(1.0, summary)
        altered = copy.deepcopy(summary)
        altered["first_attempt_phase"] = "regular"
        with self.assertRaisesRegex(ValueError, "frozen break"):
            _smoke_summary(reward, altered)

    def test_smoke_audit_requires_two_native_grades_and_exact_options(self) -> None:
        # A capped smoke need not be rack-paired; this mirrors the two seat-1
        # tasks Trajectory actually selected for both models.
        pairs = [_invalid_first_shot_rows()[21], _invalid_first_shot_rows()[31]]
        task_ids = {f"task-{index}": (SEED_BASE + seed, 1)
                    for index, seed in enumerate((10, 15))}
        rewards = [NS(task_id=f"task-{index}", trajectory_id=f"trajectory-{index}",
                      reward=0.0) for index in (0, 1)]
        trajectories = {
            f"trajectory-{index}": NS(
                status="completed", termination_reason="ENV_DONE",
                task_id=f"task-{index}", reward=0.0,
                reward_components=[NS(name="match_result", value=0.0,
                                      explanation=json.dumps(pairs[index][1]))])
            for index in (0, 1)
        }
        run = NS(status="completed", agent_id=PROJECT_ID, bench_id=BENCH_ID,
                 base_model_slug=MODELS["claude"], deployment_id=None,
                 parent_checkpoint_id=None, training_run_id=None,
                 task_selection=NS(split="test", available_task_count=GAME_COUNT,
                                   selected_task_count=2, max_samples=2),
                 total_rollouts=2, options=NS(**SMOKE_OPTIONS), reward_mean=0.0)
        live = NS(scored_rollouts=2, failed_rollouts=0, cancelled_rollouts=0,
                  running_rollouts=0, waiting_rollouts=0,
                  awaiting_result_rollouts=0, final_reward_mean=0.0)
        progress = NS(total_rollouts=2, terminal_rollouts=2,
                      remaining_rollouts=0, live=live)
        client = NS(
            evals=NS(runs=NS(retrieve=lambda _: run, progress=lambda _: progress),
                     rewards=NS(list_trajectory_rewards=lambda _: rewards)),
            trajectories=NS(retrieve=lambda tid, **_: trajectories[tid]))
        audited = audit_run(client, "run", "claude", "smoke", task_ids)
        self.assertEqual(audited["details"]["qwen_wins"], 2)
        self.assertEqual([x["seed"] for x in audited["details"]["selected_tasks"]],
                         [SEED_BASE + 10, SEED_BASE + 15])
        run.options.reasoning_effort = "minimal"
        with self.assertRaisesRegex(ValueError, "configuration"):
            audit_run(client, "run", "claude", "smoke", task_ids)
        run.options.reasoning_effort = "medium"
        trajectories["trajectory-0"].termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "native game"):
            audit_run(client, "run", "claude", "smoke", task_ids)

    def test_full_sensitivity_is_rack_paired(self) -> None:
        tasks = {f"{seed}-{seat}": (seed, seat)
                 for seed in range(SEED_BASE, SEED_BASE + RACKS) for seat in (0, 1)}
        medium = {"scope": "full", "run_id": "medium",
                  "task_rewards": {key: 1.0 for key in tasks},
                  "details": {"actor_wins": GAME_COUNT}}
        minimal = {"scope": "full", "run_id": "minimal",
                   "task_rewards": {key: 0.0 for key in tasks},
                   "details": {"actor_wins": 0}}
        result = compare_full(medium, minimal, tasks)
        self.assertEqual(result["mean_actor_score_delta_medium_minus_minimal"], 1.0)
        self.assertEqual(result["paired_rack_bootstrap_95_percent_interval"], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "different tasks"):
            compare_full(medium, minimal | {"task_rewards": {}}, tasks)


if __name__ == "__main__":
    unittest.main()
