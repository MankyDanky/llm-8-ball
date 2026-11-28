"""Read-only post-league comparison must use native, paired match outcomes."""

import json
import unittest
from types import SimpleNamespace as NS

from match_cloud_v4.snapshots import verify_snapshots
from match_cloud_v4_compare import MatchRun, compare_runs, read_match_run
from match_cloud_v4_run import GAME_COUNT, MODELS, OPTIONS, RACK_SEEDS, SPEC_NAME


def fake_client():
    snapshots = verify_snapshots()
    tasks = []
    rewards = []
    trajectories = {}
    for seed in range(RACK_SEEDS):
        for seat in (0, 1):
            task_id = f"task-{seed}-{seat}"
            trajectory_id = f"trajectory-{seed}-{seat}"
            tasks.append(NS(
                task_id=task_id,
                label=f"v4-post-break-seed-{seed:02d}-seat-{seat}",
                split="test", runtime_id="runtime",
                run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {seat}",
                env_vars={"POOL_BOT_DEPLOYMENT_ID": "dpy_baseline"},
            ))
            summary = {
                "seed": seed, "actor_seat": seat, "winner": seat,
                "opening": "neutral_post_break_v4",
                "snapshot_sha256": snapshots[seed]["state_sha256"],
                "ending": "eight_ball", "shots": 15,
                "groups": ["solids", "stripes"],
                "terminal_shot": {
                    "player": seat, "foul": False, "scratch": False,
                    "early_eight": False,
                },
                "actor_fouls": 0, "qwen_fouls": 0,
                "actor_called_pots": 7, "qwen_called_pots": 0,
            }
            rewards.append(NS(task_id=task_id, trajectory_id=trajectory_id, reward=1.0))
            trajectories[trajectory_id] = NS(
                termination_reason="ENV_DONE",
                reward_components=[NS(name="match_result", value=1.0,
                                      explanation=json.dumps(summary))],
            )
    run = NS(status="completed", base_model_slug=MODELS["claude"],
             bench_id="bench", task_selection=NS(split="test", selected_task_count=GAME_COUNT),
             options=NS(**OPTIONS), reward_mean=1.0)
    progress = NS(total_rollouts=GAME_COUNT, remaining_rollouts=0,
                  live=NS(scored_rollouts=GAME_COUNT, failed_rollouts=0,
                          cancelled_rollouts=0))
    client = NS(
        specs=NS(
            retrieve=lambda _: NS(name=SPEC_NAME),
            tasks=NS(list=lambda _: tasks),
            runtimes=NS(list=lambda _: [NS(runtime_id="runtime", content_hash="frozen-hash")]),
        ),
        evals=NS(
            runs=NS(retrieve=lambda _: run, progress=lambda _: progress),
            rewards=NS(list_trajectory_rewards=lambda _: rewards),
        ),
        trajectories=NS(retrieve=lambda tid, **_: trajectories[tid]),
    )
    return client, tasks, rewards, trajectories, run


class MatchComparisonTests(unittest.TestCase):
    def test_reads_all_native_outcomes_and_inverts_actor_reward(self):
        client, *_ = fake_client()
        result = read_match_run(client, "evr_test", MODELS["claude"],
                                "dpy_baseline", "cpt_baseline")
        self.assertEqual(result.runtime_hash, "frozen-hash")
        self.assertEqual(len(result.qwen_scores), GAME_COUNT)
        self.assertEqual(set(result.qwen_scores.values()), {0.0})
        self.assertEqual(result.summary["actor_wins"], GAME_COUNT)

    def test_rejects_changed_settings_or_task_identity(self):
        client, tasks, _, _, run = fake_client()
        run.options.temperature = 1.0
        with self.assertRaisesRegex(ValueError, "inference options"):
            read_match_run(client, "evr_test", MODELS["claude"],
                           "dpy_baseline", "cpt_baseline")
        run.options.temperature = 0.0
        tasks[0].env_vars["POOL_BOT_DEPLOYMENT_ID"] = "dpy_wrong"
        with self.assertRaisesRegex(ValueError, "task mapping or deployment"):
            read_match_run(client, "evr_test", MODELS["claude"],
                           "dpy_baseline", "cpt_baseline")

    def test_comparison_pairs_both_seats_and_requires_same_runtime_content(self):
        identities = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
        summary = {"endings": {"eight_ball": GAME_COUNT},
                   "terminal_eight_outcomes": {}}
        baseline = MatchRun("old", "bench-old", "runtime-old", "same-hash",
                            MODELS["gpt"], "dpy_old", "cpt_old",
                            {key: 0.0 for key in identities}, summary)
        candidate = MatchRun("new", "bench-new", "runtime-new", "same-hash",
                             MODELS["gpt"], "dpy_new", "cpt_new",
                             {key: 1.0 for key in identities}, summary)
        report = compare_runs(baseline, candidate)
        self.assertEqual(report["candidate_minus_baseline"], 1.0)
        self.assertEqual(report["paired_games"]["candidate_better"], GAME_COUNT)
        self.assertEqual(report["paired_rack_bootstrap_95_percent_interval"], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "different harness"):
            compare_runs(baseline, MatchRun(
                "new", "bench-new", "runtime-new", "different-hash", MODELS["gpt"],
                "dpy_new", "cpt_new", candidate.qwen_scores, summary))
        with self.assertRaisesRegex(ValueError, "different opening-seat"):
            compare_runs(baseline, MatchRun(
                "new", "bench-new", "runtime-new", "same-hash", MODELS["gpt"],
                "dpy_new", "cpt_new", {(0, 0): 1.0}, summary))


if __name__ == "__main__":
    unittest.main()
