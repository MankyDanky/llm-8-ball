"""Native result audit must not infer wins from incomplete or mismatched games."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from match_cloud_v6.harness import load_snapshot
from match_cloud_v6_run import (GAME_COUNT, MODELS, OPTIONS, RACK_SEEDS,
                                SPEC_NAME, report_eval)


class FakeClient:
    def __init__(self):
        self.tasks = []
        self.rewards = []
        self.trajectories_by_id = {}
        for seed in range(RACK_SEEDS):
            snapshot_hash = load_snapshot(seed)["state_sha256"]
            for seat in (0, 1):
                task_id = f"task-{seed}-{seat}"
                trajectory_id = f"trajectory-{seed}-{seat}"
                self.tasks.append(SimpleNamespace(
                    task_id=task_id,
                    label=f"v6-league-prompt-seed-{seed:02d}-seat-{seat}",
                    split="test", runtime_id="runtime",
                    run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {seat}",
                    env_vars={"POOL_BOT_DEPLOYMENT_ID": "dpy_test"},
                ))
                self.rewards.append(SimpleNamespace(
                    task_id=task_id, trajectory_id=trajectory_id, reward=0.0))
                summary = {
                    "seed": seed, "actor_seat": seat, "winner": 1 - seat,
                    "opening": "neutral_post_break_v4",
                    "snapshot_sha256": snapshot_hash,
                    "ending": "invalid_actor_shot", "invalid": "bad JSON",
                    "shots": 0, "groups": ["open", "open"], "terminal_shot": None,
                    "actor_fouls": 0, "qwen_fouls": 0,
                    "actor_called_pots": 0, "qwen_called_pots": 0,
                }
                component = SimpleNamespace(name="match_result", value=0.0,
                                            explanation=json.dumps(summary))
                self.trajectories_by_id[trajectory_id] = SimpleNamespace(
                    termination_reason="ENV_DONE", reward_components=[component])
        self.run = SimpleNamespace(
            status="completed", bench_id="bm_test",
            base_model_slug=MODELS["claude"],
            task_selection=SimpleNamespace(split="test", selected_task_count=GAME_COUNT),
            options=SimpleNamespace(**OPTIONS), reward_mean=0.0,
        )
        self.progress = SimpleNamespace(
            total_rollouts=GAME_COUNT, remaining_rollouts=0,
            live=SimpleNamespace(scored_rollouts=GAME_COUNT),
        )
        self.specs = SimpleNamespace(
            retrieve=lambda _id: SimpleNamespace(name=SPEC_NAME),
            tasks=SimpleNamespace(list=lambda _id: self.tasks),
            runtimes=SimpleNamespace(list=lambda _id: [SimpleNamespace(
                runtime_id="runtime", content_hash="frozen-runtime-hash")]),
        )
        self.evals = SimpleNamespace(
            runs=SimpleNamespace(retrieve=lambda _id: self.run,
                                 progress=lambda _id: self.progress),
            rewards=SimpleNamespace(list_trajectory_rewards=lambda _id: self.rewards),
        )
        self.trajectories = SimpleNamespace(
            retrieve=lambda tid, **_kwargs: self.trajectories_by_id[tid],
        )


class MatchV6ReportTests(unittest.TestCase):
    def test_all_native_outcomes_are_converted_from_actor_to_qwen(self):
        client = FakeClient()
        result = report_eval(client, "bm_test", "dpy_test", "evr_test", "claude")
        self.assertEqual(result["games"], 100)
        self.assertEqual(result["qwen_wins"], 100)
        self.assertEqual(result["opponent_wins"], 0)
        self.assertEqual(result["qwen_match_score"], 1.0)
        self.assertEqual(result["runtime_hash"], "frozen-runtime-hash")

    def test_incomplete_or_misassigned_native_game_is_rejected(self):
        client = FakeClient()
        client.trajectories_by_id["trajectory-0-0"].termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "TRUNCATION"):
            report_eval(client, "bm_test", "dpy_test", "evr_test", "claude")
        client.trajectories_by_id["trajectory-0-0"].termination_reason = "ENV_DONE"
        component = client.trajectories_by_id["trajectory-0-0"].reward_components[0]
        wrong = json.loads(component.explanation)
        wrong["actor_seat"] = 1
        component.explanation = json.dumps(wrong)
        with self.assertRaisesRegex(ValueError, "summary differs from task identity"):
            report_eval(client, "bm_test", "dpy_test", "evr_test", "claude")


if __name__ == "__main__":
    unittest.main()
