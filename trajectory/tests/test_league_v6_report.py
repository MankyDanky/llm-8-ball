"""The v6 report audits all native games before comparing paired openings."""

import json
import unittest
from types import SimpleNamespace as NS

import league_v6_report as report
from league_v6_run import INFERENCE
from tests.test_league_v4_report import fixture as v4_fixture


def fixture(*, changed=None):
    client, hashes, run, progress, tasks, rewards, trajectories = v4_fixture(
        changed=changed)
    client.specs.retrieve.return_value.name = report.SPEC_NAME
    for episode, task in enumerate(tasks):
        task.label = f"league-v6-test-{episode:05d}"
        task.run_command = (
            f"python -u -m league_v6.harness --episode-id {episode} "
            "--split test --opponent frozen "
            f"--deployment-id {report.DEFAULT_STEP49_DEPLOYMENT}"
        )
    run.options = NS(**{name: INFERENCE.get(name) for name in report.OPTION_NAMES})
    return client, hashes, run, progress, tasks, rewards, trajectories


def read(fx, run_id="evr_v6"):
    return report.read_run(fx[0], run_id, workers=1, bootstrap_samples=100,
                           opening_hashes=fx[1])


class LeagueV6ReportTests(unittest.TestCase):
    def test_audits_all_games_and_reports_pairwise_result(self):
        baseline = read(fixture())
        candidate = read(fixture(changed={4: 1}), "evr_candidate")
        summary = baseline.summary
        self.assertEqual(summary["games"], 80)
        self.assertEqual(summary["wins"] + summary["draws"] + summary["losses"], 80)
        self.assertEqual(summary["fouls"], {"actor": 78, "opponent": 78})
        self.assertEqual(summary["called_pots"], {"actor": 156, "opponent": 156})
        self.assertTrue(summary["called_pots_include_possible_fouls"])
        self.assertIn("undetermined", summary["legal_called_pots"])
        self.assertEqual(summary["opponent_deployment_id"],
                         report.DEFAULT_STEP49_DEPLOYMENT)
        paired = report.compare_runs(baseline, candidate, bootstrap_samples=100)
        self.assertEqual(paired["paired_racks"], 40)
        self.assertEqual(paired["candidate_minus_baseline_match_score"], -1 / 80)
        self.assertEqual(paired["paired_outcomes"], {
            "candidate_better": 0, "same": 79, "candidate_worse": 1,
        })
        self.assertEqual(len(paired["paired_rack_bootstrap_match_score_95_percent_interval"]), 2)
        fx = fixture()
        read(fx)
        fx[0].evals.create.assert_not_called()
        fx[0].trajectories.log_reward.assert_not_called()

    def test_rejects_task_and_opponent_drift(self):
        fx = fixture()
        fx[4][1].run_command = fx[4][1].run_command.replace(
            report.DEFAULT_STEP49_DEPLOYMENT, "dpy_wrong")
        with self.assertRaisesRegex(ValueError, "Unexpected or repeated test task"):
            read(fx)
        fx = fixture()
        fx[4][1].label = "league-v6-test-00000"
        with self.assertRaisesRegex(ValueError, "Unexpected or repeated test task"):
            read(fx)
        fx = fixture()
        fx[4].pop()
        with self.assertRaisesRegex(ValueError, "complete 80 test games"):
            read(fx)
        fx = fixture()
        fx[4][0].env_vars = {}
        with self.assertRaisesRegex(ValueError, "Unexpected or repeated test task"):
            read(fx)

    def test_rejects_model_options_and_missing_grades(self):
        fx = fixture()
        fx[2].base_model_slug = "other-model"
        with self.assertRaisesRegex(ValueError, "unexpected model"):
            read(fx)
        fx = fixture()
        fx[2].options.temperature = 1.0
        with self.assertRaisesRegex(ValueError, "changed inference setting temperature"):
            read(fx)
        fx = fixture()
        fx[3].live.scored_rollouts = 79
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read(fx)
        fx = fixture()
        fx[5].pop()
        with self.assertRaisesRegex(ValueError, "79 native rewards"):
            read(fx)

    def test_rejects_native_termination_opening_and_reward_mismatch(self):
        fx = fixture()
        fx[6]["traj_1"].termination_reason = "TRUNCATION"
        with self.assertRaisesRegex(ValueError, "ENV_DONE"):
            read(fx)
        fx = fixture()
        component = fx[6]["traj_1"].reward_components[0]
        explanation = json.loads(component.explanation)
        explanation["opening_sha256"] = "wrong"
        component.explanation = json.dumps(explanation)
        with self.assertRaisesRegex(ValueError, "identity or opening"):
            read(fx)
        fx = fixture()
        fx[6]["traj_4"].reward_components[1].value = 0.5
        with self.assertRaisesRegex(ValueError, "native outcome component"):
            read(fx)


if __name__ == "__main__":
    unittest.main()
