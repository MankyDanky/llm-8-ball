"""Offline identities, native replay, and paired promotion criteria."""

from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from search_guided_promotion_v1.harness import REWARD_NAME, play_game
from search_guided_promotion_v1.openings import (audit_prior_openings,
                                                 game_identities, identities,
                                                 verify_openings)
from search_guided_promotion_v1.packaging import stage_runtime
from search_guided_promotion_v1.report import audit_case, summarize_pair
from search_guided_promotion_v1.spec import build_spec
from search_guided_promotion_v1_run import budget_gate, plan
from decision_v10.opponent import GuardedSearchOpponent
from search_guided_promotion_v1 import harness as gate_harness


def _step(prompt: list[dict], raw: str) -> NS:
    return NS(messages=[NS(**row) for row in
                        prompt + [{"role": "assistant", "content": raw}]])


class PromotionGateTests(unittest.TestCase):
    def test_fresh_openings_and_exact_manifest(self) -> None:
        openings = verify_openings()
        self.assertEqual(len(openings), 410)
        self.assertGreaterEqual(audit_prior_openings(), 1000)
        self.assertEqual(len(identities("dev")), 10)
        self.assertEqual(len(identities("confirm")), 400)
        for stage, games in (("dev", 40), ("confirm", 1600)):
            self.assertEqual(len(game_identities(stage)), games)
            self.assertEqual(len(set(game_identities(stage))), games)
            spec = build_spec(stage)
            self.assertEqual(len(spec.tasks), games)
            self.assertEqual(len({task.name for task in spec.tasks}), games)
            self.assertEqual({task.split for task in spec.tasks}, {"test"})

    def test_staged_runtime_has_full_controls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "search_guided_promotion_v1" /
                             "confirm_post.jsonl").exists())
            self.assertIn("angle_deg", (root / "physics_v3/schema.py").read_text())
            self.assertIn("side_spin", (root / "physics_v3/schema.py").read_text())
            self.assertIn("opponent group", (root / "league_v4/harness.py").read_text())

    def test_offline_plan_and_cost_stops(self) -> None:
        self.assertFalse(plan()["cloud_resource_created"])
        saved = {"candidate_training_id": "trn_candidate",
                 "pilot_checkpoint_eval_id": "evr_checkpoint",
                 "evals": {"dev": {"baseline": "evr_dev_base",
                                    "candidate": "evr_dev_cand"}}}
        costs = {"evr_a39d358f39964005bb8c73d4c0692974": 1.0,
                 "trn_candidate": 1.0, "evr_checkpoint": 1.0,
                 "evr_dev_base": 0.2, "evr_dev_cand": 0.2}
        with (patch("search_guided_promotion_v1_run.require_selection"),
              patch("search_guided_promotion_v1_run.posted_costs",
                    return_value=(600.0, costs)),
              patch("search_guided_promotion_v1_run.in_flight_runs",
                    return_value=[])):
            self.assertTrue(budget_gate(NS(), saved, "dev")["passes"])
        dev_rows = [{"fixed_usage": {"calls": 1, "usage_reported_calls": 1,
                                     "prompt_tokens_when_reported": 100,
                                     "completion_tokens_when_reported": 20}}
                    for _ in range(40)]
        dev_rows += [{"fixed_usage": {"calls": 0, "usage_reported_calls": 0,
                                      "prompt_tokens_when_reported": 0,
                                      "completion_tokens_when_reported": 0}}
                     for _ in range(40)]
        report = {"baseline": {"rows": dev_rows[:40]},
                  "candidate": {"rows": dev_rows[40:]}}
        client = NS(evals=NS(list_models=lambda: NS(items=[
            NS(base_model_slug="Qwen/Qwen3.6-35B-A3B",
               pricing=NS(input=0.5, output=1.5))])))
        with (patch("search_guided_promotion_v1_run.require_selection"),
              patch("search_guided_promotion_v1_run.require_dev_report",
                    return_value=report),
              patch("search_guided_promotion_v1_run.posted_costs",
                    return_value=(600.0, costs)),
              patch("search_guided_promotion_v1_run.in_flight_runs",
                    return_value=[])):
            result = budget_gate(client, saved, "confirm")
            self.assertTrue(result["passes"])
            self.assertEqual(result["projected_whole_stage_usd_with_margin"], 62.4)
        with (patch("search_guided_promotion_v1_run.require_selection"),
              patch("search_guided_promotion_v1_run.require_dev_report",
                    return_value=report),
              patch("search_guided_promotion_v1_run.posted_costs",
                    return_value=(650.0, costs)),
              patch("search_guided_promotion_v1_run.in_flight_runs",
                    return_value=[])):
            with self.assertRaisesRegex(RuntimeError, "budget failed"):
                budget_gate(client, saved, "confirm")

    def test_native_replay_search_and_fixed(self) -> None:
        for opponent, seat in (("search24", 1), ("step49", 1)):
            actor_steps = []
            fixed_steps = []

            def actor_reply(prompt):
                actor_steps.append(_step(prompt, "not json"))
                return "not json", None

            def fixed_reply(task, observation):
                del task
                prompt = [{"role": "system", "content": __import__(
                    "physics_v3.prompt", fromlist=["SYSTEM_PROMPT"]).SYSTEM_PROMPT},
                          {"role": "user", "content": observation}]
                fixed_steps.append(_step(prompt, "not json"))
                return "not json"

            reward, summary = play_game(
                "dev", "post", 2_510_000_000, opponent, seat,
                actor_reply, fixed_reply if opponent == "step49" else None)
            summary["actor_trajectory_id"] = "t_actor"
            summary["fixed_trajectory_id"] = (
                "t_fixed" if opponent == "step49" else None)
            if opponent == "step49":
                summary["fixed_usage"] = {
                    "calls": len(fixed_steps), "elapsed_seconds": 0.1,
                    "usage_reported_calls": 0,
                    "prompt_tokens_when_reported": 0,
                    "completion_tokens_when_reported": 0,
                }
            item = NS(task_id="task", trajectory_id="t_actor", reward=reward)
            actor = NS(status="completed", termination_reason="ENV_DONE",
                       task_id="task", reward=reward, num_steps=len(actor_steps),
                       steps=actor_steps,
                       reward_components=[NS(name=REWARD_NAME, value=reward,
                                             weight=1.0,
                                             explanation=json.dumps(summary))])
            fixed = (NS(status="completed", termination_reason="ENV_DONE",
                        num_steps=len(fixed_steps), steps=fixed_steps)
                     if opponent == "step49" else None)
            audited = audit_case(item, actor, fixed, stage="dev", kind="post",
                                 seed=2_510_000_000, opponent=opponent, seat=seat)
            self.assertEqual(audited["reward"], reward)
            self.assertEqual(audited["winner"], summary["winner"])
            if actor_steps:
                actor_steps[0].messages[1].content += " altered"
                with self.assertRaisesRegex(RuntimeError, "prompt"):
                    audit_case(item, actor, fixed, stage="dev", kind="post",
                               seed=2_510_000_000, opponent=opponent, seat=seat)

    def test_complete_guarded_game_replays_every_event(self) -> None:
        original_start = gate_harness._start_game
        game_box = {}

        def start(opening):
            game = original_start(opening)
            game_box["game"] = game
            return game

        steps = []
        policy = GuardedSearchOpponent(8)

        def actor_reply(prompt):
            raw = policy(game_box["game"].task(), prompt[1]["content"])
            steps.append(_step(prompt, raw))
            return raw, None

        with patch.object(gate_harness, "_start_game", side_effect=start):
            reward, summary = play_game("dev", "post", 2_510_000_000,
                                        "search24", 0, actor_reply)
        self.assertEqual(summary["ending"], "eight_ball")
        self.assertGreater(summary["shots"], 1)
        self.assertGreater(summary["actor_calls"], 1)
        summary["actor_trajectory_id"] = "t_actor"
        summary["fixed_trajectory_id"] = None
        item = NS(task_id="task", trajectory_id="t_actor", reward=reward)
        actor = NS(status="completed", termination_reason="ENV_DONE",
                   task_id="task", reward=reward, num_steps=len(steps),
                   steps=steps,
                   reward_components=[NS(name=REWARD_NAME, value=reward,
                                         weight=1.0,
                                         explanation=json.dumps(summary))])
        row = audit_case(item, actor, None, stage="dev", kind="post",
                         seed=2_510_000_000, opponent="search24", seat=0)
        self.assertEqual(row["shots"], summary["shots"])
        self.assertEqual(row["winner"], summary["winner"])

    @staticmethod
    def _rows(stage: str) -> tuple[list[dict], list[dict]]:
        base, cand = [], []
        for kind, seed, opponent, seat in game_identities(stage):
            i = seed - next(first_seed for this_kind, first_seed in identities(stage)
                            if this_kind == kind)
            j = i % 10
            base_win = j < (4 if opponent == "step49" else 5)
            cand_win = j < (7 if opponent == "step49" else 6)
            shared = {"stage": stage, "kind": kind, "seed": seed,
                      "opponent": opponent, "seat": seat,
                      "ending": "eight_ball"}
            base.append(shared | {"reward": float(base_win)})
            cand.append(shared | {"reward": float(cand_win)})
        return base, cand

    def test_paired_confirmation_requires_direct_win_rate_and_ci(self) -> None:
        base, cand = self._rows("confirm")
        report = summarize_pair("confirm", base, cand, samples=1000)
        self.assertTrue(report["promotion_gate"]["passed"])
        self.assertGreater(report["opponents"]["step49"]["candidate_win_rate"], 0.5)
        self.assertGreater(report["opponents"]["step49"]
                           ["paired_rack_bootstrap_95_interval"][0], 0)
        with self.assertRaisesRegex(RuntimeError, "duplicated"):
            summarize_pair("confirm", base + [base[0]], cand, samples=1000)
        for row in cand:
            if row["opponent"] == "step49":
                row["reward"] = next(control["reward"] for control in base
                                     if (control["kind"], control["seed"],
                                         control["opponent"], control["seat"]) ==
                                     (row["kind"], row["seed"],
                                      row["opponent"], row["seat"]))
        report = summarize_pair("confirm", base, cand, samples=1000)
        self.assertFalse(report["promotion_gate"]["passed"])
        self.assertFalse(report["promotion_gate"]["criteria"]
                         ["candidate_direct_step49_win_rate_above_half"])


if __name__ == "__main__":
    unittest.main()
