"""Offline checks for the 80-game strategic league report."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import league_v9_report as report


def native_game(episode: int, *, winner: int | None = None):
    seat = episode % 2
    seed = report.TEST_SEED_BASE + episode // 2
    if winner is None:
        winner = seat
    outcome = float(winner == seat)
    details = {
        "episode_id": episode, "split": "test", "rack_seed": seed,
        "actor_seat": seat, "winner": winner, "ending": "eight_ball",
        "termination_reason": "ENV_DONE", "shots": 1,
        "actor_shots": 1, "opponent_shots": 0,
        "actor_fouls": 0, "opponent_fouls": 0,
        "actor_called_pots": 1, "opponent_called_pots": 0,
        "groups": ["solids", "stripes"], "opening_sha256": f"sha{seed}",
        "actor_shot_quality": 1.0, "outcome": outcome,
        "reward": round(0.8 * outcome + 0.2, 6), "invalid_action": None,
        "reward_version": report.REWARD_VERSION,
        "actor_quality_records": [{"quality": 1.0, "kind": "legal_eight",
                                   "successor_opportunity": None}],
    }
    item = Obj(task_id=f"task_{episode}", trajectory_id=f"traj_{episode}",
               reward=details["reward"])
    trajectory = Obj(
        status="completed", termination_reason="ENV_DONE",
        task_id=item.task_id, reward=item.reward,
        reward_components=[
            Obj(name=report.REWARD_COMPONENT, weight=1, value=item.reward,
                scaled_value=item.reward, explanation=json.dumps(details)),
            Obj(name=report.OUTCOME_COMPONENT, weight=0, value=outcome,
                scaled_value=0, explanation=None),
        ],
    )
    return item, trajectory, details


class LeagueV9ReportTests(unittest.TestCase):
    def test_exact_paired_manifest_and_opponent(self):
        tasks = [Obj(task_id=f"task_{i}", split="test",
                     label=f"league-v9-test-{i:05d}", runtime_id="rte_one",
                     env_vars={"POOL_MATCH_ORG_KEY": "secret-ref"},
                     run_command=(f"python -u -m league_v9.harness --episode-id {i} "
                                  "--split test --opponent frozen --deployment-id "
                                  f"{report.DEFAULT_STEP49_DEPLOYMENT}"))
                 for i in range(report.TEST_GAMES)]
        client = Obj(specs=Obj(retrieve=lambda _: Obj(name=report.SPEC_NAME),
                              tasks=Obj(list=lambda *_args, **_kwargs: tasks)))
        mapping, runtime = report.task_map(client, "bm_one")
        self.assertEqual((len(mapping), runtime), (80, "rte_one"))
        tasks[1].run_command = tasks[1].run_command.replace(
            report.DEFAULT_STEP49_DEPLOYMENT, "dpy_other",
        )
        with self.assertRaisesRegex(ValueError, "invalid"):
            report.task_map(client, "bm_one")

    def test_native_reward_outcome_and_quality_formula(self):
        item, trajectory, details = native_game(0)
        client = Obj(trajectories=Obj(retrieve=lambda *_args, **_kwargs: trajectory))
        identity = (report.TEST_SEED_BASE, 0)
        audited = report.audit_reward(client, item, identity, details["opening_sha256"])
        self.assertEqual((audited["outcome"], audited["native_reward"]), (1.0, 1.0))
        details["actor_quality_records"][0]["quality"] = 0.5
        trajectory.reward_components[0].explanation = json.dumps(details)
        with self.assertRaisesRegex(ValueError, "quality formula"):
            report.audit_reward(client, item, identity, details["opening_sha256"])
        details["actor_quality_records"][0]["quality"] = 1.0
        trajectory.reward_components[0].explanation = json.dumps(details)
        trajectory.termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "ENV_DONE"):
            report.audit_reward(client, item, identity, details["opening_sha256"])

    def test_native_reward_matches_python311_halfway_sum(self):
        item, trajectory, details = native_game(0, winner=1)
        details["shots"] = details["actor_shots"] = 10
        details["actor_called_pots"] = 5
        details["actor_fouls"] = 1
        details["actor_quality_records"] = [
            {"kind": kind, "quality": quality, "successor_opportunity": opportunity}
            for kind, quality, opportunity in (
                ("called_pot", 0.582858, 0.009528),
                ("missed_call", 0.257546, 0.407012),
                ("foul", 0.0, None),
                ("called_pot", 0.742457, 0.541522),
                ("called_pot", 0.582073, 0.006911),
                ("missed_call", 0.164794, 0.672016),
                ("called_pot", 0.58003, 0.000101),
                ("missed_call", 0.207488, 0.550033),
                ("called_pot", 0.580523, 0.001744),
                ("missed_call", 0.105656, 0.840983),
            )
        ]
        details["actor_shot_quality"] = 0.380343
        details["reward"] = item.reward = trajectory.reward = 0.076069
        trajectory.reward_components[0].value = 0.076069
        trajectory.reward_components[0].scaled_value = 0.076069
        trajectory.reward_components[0].explanation = json.dumps(details)
        client = Obj(trajectories=Obj(retrieve=lambda *_args, **_kwargs: trajectory))
        audited = report.audit_reward(
            client, item, (report.TEST_SEED_BASE, 0), details["opening_sha256"],
        )
        self.assertEqual(audited["native_reward"], 0.076069)
        details["reward"] = 0.076079
        trajectory.reward_components[0].explanation = json.dumps(details)
        with self.assertRaisesRegex(ValueError, "80/20 reward formula"):
            report.audit_reward(
                client, item, (report.TEST_SEED_BASE, 0), details["opening_sha256"],
            )

    def test_read_gate_and_paired_rack_bootstrap(self):
        games = [native_game(i) for i in range(4)]
        rewards = [item for item, _, _ in games]
        trajectories = {item.trajectory_id: trajectory for item, trajectory, _ in games}
        mapping = {item.task_id: (report.TEST_SEED_BASE + i // 2, i % 2)
                   for i, item in enumerate(rewards)}
        run = Obj(status="completed", reward_mean=1.0, agent_id="agt_one",
                  bench_id="bm_one", base_model_slug=report.MODEL,
                  parent_checkpoint_id="cpt_one", total_rollouts=4,
                  task_selection=Obj(split="test", selected_task_count=4,
                                     available_task_count=4),
                  options=Obj(**report.INFERENCE))
        live = Obj(scored_rollouts=4, failed_rollouts=0, cancelled_rollouts=0,
                   running_rollouts=0, waiting_rollouts=0,
                   awaiting_result_rollouts=0, final_reward_mean=1.0)
        progress = Obj(total_rollouts=4, remaining_rollouts=0, live=live)
        client = Obj(
            evals=Obj(runs=Obj(retrieve=lambda _: run, progress=lambda _: progress),
                      rewards=Obj(list_trajectory_rewards=lambda *_args, **_kwargs: rewards)),
            trajectories=Obj(retrieve=lambda tid, **_kwargs: trajectories[tid]),
        )
        hashes = {report.TEST_SEED_BASE + i: f"sha{report.TEST_SEED_BASE+i}"
                  for i in range(2)}
        with (patch.object(report, "TEST_OPENINGS", 2),
              patch.object(report, "TEST_GAMES", 4),
              patch.object(report, "task_map", return_value=(mapping, "rte_one"))):
            baseline = report.read_run(
                client, "evr_before", expected_bench_id="bm_one",
                expected_checkpoint_id="cpt_one", expected_project_id="agt_one",
                opening_hashes=hashes, workers=1, bootstrap_samples=100,
            )
            self.assertEqual(baseline.summary["wins"], 4)
            rows = {identity: row.copy() for identity, row in baseline.rows.items()}
            rows[(report.TEST_SEED_BASE, 0)]["outcome"] = 0.0
            candidate = report.LeagueRun(
                "evr_after", "bm_one", "agt_one", "cpt_two", report.MODEL,
                baseline.options, baseline.opponent_id, "rte_one", rows, {},
            )
            compared = report.compare_runs(baseline, candidate, bootstrap_samples=100)
            self.assertEqual(compared["candidate_minus_baseline_win_rate"], -0.25)
            self.assertEqual(compared["paired_racks"], 2)
            candidate.rows[(report.TEST_SEED_BASE, 0)]["opening_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "changed"):
                report.compare_runs(baseline, candidate, bootstrap_samples=100)
            run.parent_checkpoint_id = "cpt_wrong"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                report.read_run(client, "evr_before", expected_bench_id="bm_one",
                                expected_checkpoint_id="cpt_one",
                                expected_project_id="agt_one", opening_hashes=hashes,
                                workers=1)


if __name__ == "__main__":
    unittest.main()
