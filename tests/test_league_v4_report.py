"""Native league report rejects incomplete and internally inconsistent games."""

import copy
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import league_v4_report as report


def fixture(*, run_id="evr_baseline", changed=None):
    """Build a full paired 80-game read-only Trajectory response fixture."""
    client = MagicMock()
    hashes = {report.TEST_SEED_BASE + rack: f"opening-hash-{rack}"
              for rack in range(report.TEST_OPENINGS)}
    tasks = []
    rewards = []
    trajectories = {}
    for episode in range(report.GAME_COUNT):
        seed = report.TEST_SEED_BASE + episode // 2
        seat = episode % 2
        task_id = f"bmt_{episode}"
        trajectory_id = f"traj_{episode}"
        tasks.append(NS(
            task_id=task_id, label=f"league-v4-test-{episode:05d}", split="test",
            runtime_id="rt_league", env_vars={"POOL_MATCH_ORG_KEY": "secret-ref"},
            run_command=("python -u /app/league_v4/harness.py "
                         f"--episode-id {episode} --split test --opponent frozen "
                         "--deployment-id dpy_fixed"),
        ))
        ending = "eight_ball"
        winner = seat if episode % 3 else 1 - seat
        shots, actor_shots, opponent_shots = 20, 10, 10
        invalid_action = None
        groups = ["solids", "stripes"]
        if episode == 0:
            ending, winner = "invalid_actor_shot", 1 - seat
            shots = actor_shots = opponent_shots = 0
            invalid_action, groups = "invalid JSON", ["open", "open"]
        elif episode == 1:
            ending, winner = "invalid_opponent_shot", seat
            shots = actor_shots = opponent_shots = 0
            invalid_action, groups = "invalid JSON", ["open", "open"]
        elif episode == 2:
            ending, winner = "shot_limit", None
            shots, actor_shots, opponent_shots = 80, 40, 40
        if changed and episode in changed:
            winner = changed[episode]
        outcome = 0.5 if winner is None else float(winner == seat)
        reward = round(0.92 * outcome + 0.08 * 0.5, 6)
        summary = {
            "episode_id": episode, "split": "test", "rack_seed": seed,
            "actor_seat": seat, "winner": winner, "ending": ending,
            "termination_reason": "ENV_DONE", "shots": shots,
            "actor_shots": actor_shots, "opponent_shots": opponent_shots,
            "actor_fouls": 1 if actor_shots else 0,
            "opponent_fouls": 1 if opponent_shots else 0,
            "actor_called_pots": 2 if actor_shots else 0,
            "opponent_called_pots": 2 if opponent_shots else 0,
            "groups": groups, "opening_sha256": hashes[seed],
            "actor_shot_quality": 0.5, "outcome": outcome,
            "reward": reward, "invalid_action": invalid_action,
        }
        rewards.append(NS(task_id=task_id, trajectory_id=trajectory_id, reward=reward))
        trajectories[trajectory_id] = NS(
            trajectory_id=trajectory_id, status="completed", termination_reason="ENV_DONE",
            task_id=task_id, reward=reward,
            reward_components=[
                NS(name=report.REWARD_COMPONENT, value=reward, weight=1,
                   explanation=json.dumps(summary)),
                NS(name=report.OUTCOME_COMPONENT, value=outcome, weight=0,
                   explanation=""),
            ],
        )
    mean_reward = sum(item.reward for item in rewards) / report.GAME_COUNT
    run = NS(status="completed", reward_mean=mean_reward, bench_id="bm_league",
             base_model_slug="Qwen/Qwen3.6-35B-A3B", parent_checkpoint_id="cpt_source",
             task_selection=NS(split="test", available_task_count=80,
                               selected_task_count=80),
             options=NS(**{name: None for name in report.OPTION_NAMES}))
    live = NS(scored_rollouts=80, failed_rollouts=0, cancelled_rollouts=0,
              running_rollouts=0, waiting_rollouts=0, awaiting_result_rollouts=0,
              final_reward_mean=mean_reward)
    progress = NS(total_rollouts=80, remaining_rollouts=0, live=live)
    client.specs.retrieve.return_value = NS(name=report.SPEC_NAME)
    client.specs.tasks.list.return_value = tasks
    client.evals.runs.retrieve.return_value = run
    client.evals.runs.progress.return_value = progress
    client.evals.rewards.list_trajectory_rewards.return_value = rewards
    client.trajectories.retrieve.side_effect = lambda trajectory_id, **_: trajectories[trajectory_id]
    return client, hashes, run, progress, tasks, rewards, trajectories


def read(fx, run_id="evr_baseline"):
    return report.read_run(fx[0], run_id, workers=1, bootstrap_samples=100,
                           opening_hashes=fx[1])


class LeagueReportTests(unittest.TestCase):
    def test_full_native_audit_summarizes_games_and_forfeits(self):
        fx = fixture()
        result = read(fx)
        summary = result.summary
        self.assertEqual(summary["games"], 80)
        self.assertEqual(summary["wins"] + summary["draws"] + summary["losses"], 80)
        self.assertEqual(summary["endings"], {
            "invalid_actor_shot": 1, "invalid_opponent_shot": 1,
            "shot_limit": 1, "eight_ball": 77,
        })
        self.assertEqual(summary["outcomes_by_ending"]["invalid_actor_shot"]["losses"], 1)
        self.assertEqual(summary["outcomes_by_ending"]["invalid_opponent_shot"]["wins"], 1)
        self.assertEqual(summary["outcomes_by_ending"]["shot_limit"]["draws"], 1)
        self.assertEqual(summary["eight_ball_legal_or_foul_undetermined"], 77)
        self.assertEqual(summary["actor_groups"]["open"], 2)
        self.assertEqual(summary["shot_counts"]["total"], 77 * 20 + 80)
        self.assertEqual(summary["fouls"], {"actor": 78, "opponent": 78})
        self.assertEqual(summary["called_pots"], {"actor": 156, "opponent": 156})
        self.assertEqual(summary["mean_reward"], round(fx[2].reward_mean, 6))
        self.assertEqual(len(result.rows), 80)
        fx[0].evals.create.assert_not_called()
        fx[0].trajectories.log_reward.assert_not_called()

    def test_rejects_incomplete_or_missing_native_scores(self):
        fx = fixture()
        fx[2].status = "running"
        with self.assertRaisesRegex(ValueError, "not a completed"):
            read(fx)
        fx = fixture()
        fx[3].live.scored_rollouts = 79
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read(fx)
        fx = fixture()
        fx[5].pop()
        with self.assertRaisesRegex(ValueError, "79 native rewards"):
            read(fx)
        fx = fixture()
        fx[5][1].task_id = fx[5][0].task_id
        with self.assertRaisesRegex(ValueError, "duplicate native reward"):
            read(fx)

    def test_rejects_bad_task_identity_opening_and_termination(self):
        fx = fixture()
        fx[4][1].label = "league-v4-test-00002"
        with self.assertRaisesRegex(ValueError, "Unexpected or repeated test task"):
            read(fx)
        fx = fixture()
        fx[6]["traj_1"].termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "ENV_DONE"):
            read(fx)
        fx = fixture()
        part = fx[6]["traj_1"].reward_components[0]
        details = json.loads(part.explanation)
        details["opening_sha256"] = "wrong-rack"
        part.explanation = json.dumps(details)
        with self.assertRaisesRegex(ValueError, "identity or opening"):
            read(fx)

    def test_rejects_explanation_reward_winner_and_count_mismatches(self):
        mutations = [
            (lambda d: d.update(winner=1 - d["winner"]), "outcome mismatch"),
            (lambda d: d.update(reward=d["reward"] + 0.1), "reward formula"),
            (lambda d: d.update(actor_shots=11), "shot counts differ"),
            (lambda d: d.update(actor_fouls=11), "invalid actor_fouls"),
            (lambda d: d.update(groups=["solids", "solids"]), "group assignment"),
            (lambda d: d.update(ending="shot_limit"), "shot-limit ending"),
        ]
        for mutate, message in mutations:
            with self.subTest(message=message):
                fx = fixture()
                part = fx[6]["traj_4"].reward_components[0]
                details = json.loads(part.explanation)
                mutate(details)
                part.explanation = json.dumps(details)
                with self.assertRaisesRegex(ValueError, message):
                    read(fx)
        fx = fixture()
        fx[6]["traj_4"].reward_components[1].value = 0.5
        with self.assertRaisesRegex(ValueError, "native outcome component"):
            read(fx)

    def test_paired_comparison_resamples_openings_and_rejects_setting_drift(self):
        baseline = read(fixture())
        # The fourth game is an actor win in the baseline; flip just that game.
        candidate = read(fixture(run_id="evr_candidate", changed={4: 1}))
        comparison = report.compare_runs(baseline, candidate, bootstrap_samples=100)
        self.assertEqual(comparison["candidate_minus_baseline_match_score"], -1 / 80)
        self.assertEqual(comparison["paired_outcomes"], {
            "candidate_better": 0, "same": 79, "candidate_worse": 1,
        })
        self.assertEqual(comparison["paired_racks"], 40)
        self.assertEqual(len(comparison["paired_rack_bootstrap_match_score_95_percent_interval"]), 2)
        altered = copy.copy(candidate)
        object.__setattr__(altered, "options", ("different",))
        with self.assertRaisesRegex(ValueError, "inference settings"):
            report.compare_runs(baseline, altered)
        altered = copy.copy(candidate)
        object.__setattr__(altered, "rows", copy.deepcopy(candidate.rows))
        altered.rows[report.TEST_SEED_BASE, 0]["opening_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Opening hash changed"):
            report.compare_runs(baseline, altered)


if __name__ == "__main__":
    unittest.main()
