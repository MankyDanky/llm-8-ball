"""Local protocol, frozen-opening, and native-audit tests for promotion v14."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from decision_probe_game_gate_v14.harness import (REWARD_NAME, _start_game,
                                                   play_game, probe_snapshot)
from decision_probe_game_gate_v14.openings import (audit_prior_openings,
                                                    identities, verify_openings)
from decision_probe_game_gate_v14.report import audit_case, summarize_pair
from decision_probe_game_gate_v14.spec import GAME_COUNTS, INFERENCE, build_spec
from decision_probe_game_gate_v14.packaging import stage_runtime
from decision_probe_game_gate_v14_run import (DIAGNOSTICS, HISTORICAL_EVAL_IDS,
                                                MODEL, budget_gate, plan,
                                                require_diagnostics)
from physics_v3.prompt import SYSTEM_PROMPT


def _native_step(messages: list[dict[str, str]], raw: str):
    return SimpleNamespace(messages=[SimpleNamespace(**message)
                                     for message in messages +
                                     [{"role": "assistant", "content": raw}]])


class PromotionGateTests(unittest.TestCase):
    def test_frozen_openings_and_same_protocol_manifests(self) -> None:
        self.assertEqual(len(verify_openings()), 70)
        self.assertGreater(audit_prior_openings(), 70_000)
        self.assertEqual(GAME_COUNTS, {"dev": 20, "confirm": 120})
        for stage in ("dev", "confirm"):
            spec = build_spec(stage)
            self.assertEqual(len(spec.tasks), GAME_COUNTS[stage])
            self.assertEqual({task.split for task in spec.tasks}, {"test"})
            self.assertEqual(len({task.name for task in spec.tasks}), GAME_COUNTS[stage])
            self.assertTrue(all("--deployment-id dpy_03a842c9aa154fc48ab6e6334adb1896"
                                in task.run_command for task in spec.tasks))
        self.assertEqual(INFERENCE["max_turns_per_trajectory"], 240)

    def test_snapshot_matches_current_playable_method(self) -> None:
        kind, seed = identities("dev")[0]
        game = _start_game(verify_openings()[kind, seed])
        self.assertEqual(probe_snapshot(game), game.probe_snapshot())

    def test_nonmutating_probes_and_full_v3_final_physics(self) -> None:
        kind, seed = identities("dev")[0]
        shot = json.dumps({"intent": "safety", "angle_deg": 90,
                           "power": 0.5, "side_spin": 0,
                           "top_spin": 0, "elevation_deg": 0})
        reward, summary = play_game(
            kind, seed, 0, lambda messages: (shot, {}),
            lambda task, observation: "{}")
        self.assertEqual(summary["actor_calls"], 3 * summary["actor_turns"])
        self.assertEqual(summary["moves"][0]["protocol"], "two-probe")
        self.assertEqual(len(summary["moves"][0]["probes"]), 2)
        self.assertEqual(summary["moves"][0]["before_sha256"],
                         summary["moves"][0]["probes"][0]["feedback"]["original_state_sha256"])
        self.assertEqual(summary["moves"][0]["probes"][0]["feedback"],
                         summary["moves"][0]["probes"][1]["feedback"] |
                         {"probe": 1})
        self.assertIn(reward, (0.0, 0.5, 1.0))

    def test_native_transcript_replay_catches_tampering(self) -> None:
        kind, seed = identities("dev")[0]
        steps = []

        def actor_reply(messages):
            steps.append(_native_step(messages, "{}"))
            return "{}", {}

        reward, summary = play_game(kind, seed, 0, actor_reply,
                                    lambda task, observation: "{}")
        self.assertEqual((reward, summary["ending"], summary["actor_calls"]),
                         (0.0, "invalid_actor_shot", 3))
        summary.update(actor_trajectory_id="actor-1", fixed_trajectory_id="fixed-1",
                       fixed_usage={"calls": 0, "usage_reported_calls": 0,
                                    "prompt_tokens_when_reported": 0,
                                    "completion_tokens_when_reported": 0,
                                    "elapsed_seconds": 0.0})
        item = SimpleNamespace(task_id="task-1", trajectory_id="actor-1", reward=0.0)
        component = SimpleNamespace(name=REWARD_NAME, value=0.0, weight=1.0,
                                    explanation=json.dumps(summary))
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id="task-1", reward=0.0, num_steps=3,
                                steps=steps, reward_components=[component])
        fixed = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                num_steps=0, steps=[])
        row = audit_case(item, actor, fixed, stage="dev", kind=kind,
                         seed=seed, seat=0)
        self.assertEqual(row["ending"], "invalid_actor_shot")
        steps[1].messages[0].content = "tampered prompt"
        with self.assertRaisesRegex(RuntimeError, "dialogue differs"):
            audit_case(item, actor, fixed, stage="dev", kind=kind,
                       seed=seed, seat=0)

    def test_native_replay_valid_physics_and_frozen_turn(self) -> None:
        kind, seed = identities("dev")[0]
        shot = json.dumps({"intent": "safety", "angle_deg": 90,
                           "power": 0.5, "side_spin": 0,
                           "top_spin": 0, "elevation_deg": 0})
        actor_steps, frozen_steps = [], []

        def actor_reply(messages):
            actor_steps.append(_native_step(messages, shot))
            return shot, {}

        def frozen_reply(task, observation):
            del task
            frozen_steps.append(_native_step(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": observation}], "{}"))
            return "{}"

        reward, summary = play_game(kind, seed, 0, actor_reply, frozen_reply)
        self.assertEqual((reward, summary["ending"], summary["fixed_calls"]),
                         (1.0, "invalid_fixed_shot", 1))
        summary.update(actor_trajectory_id="actor-2", fixed_trajectory_id="fixed-2",
                       fixed_usage={"calls": 1, "usage_reported_calls": 0,
                                    "prompt_tokens_when_reported": 0,
                                    "completion_tokens_when_reported": 0,
                                    "elapsed_seconds": 0.0})
        item = SimpleNamespace(task_id="task-2", trajectory_id="actor-2", reward=1.0)
        component = SimpleNamespace(name=REWARD_NAME, value=1.0, weight=1.0,
                                    explanation=json.dumps(summary))
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id="task-2", reward=1.0,
                                num_steps=len(actor_steps), steps=actor_steps,
                                reward_components=[component])
        fixed = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                num_steps=1, steps=frozen_steps)
        row = audit_case(item, actor, fixed, stage="dev", kind=kind,
                         seed=seed, seat=0)
        self.assertEqual((row["shots"], row["fixed_calls"]), (1, 1))

    def test_predeclared_paired_promotion_criteria(self) -> None:
        rows_base, rows_candidate = [], []
        for kind, seed in identities("confirm"):
            for seat in (0, 1):
                common = {"stage": "confirm", "kind": kind,
                          "seed": seed, "seat": seat,
                          "ending": "eight_ball"}
                rows_base.append(common | {"reward": 0.0})
                rows_candidate.append(common | {"reward": 1.0})
        result = summarize_pair("confirm", rows_base, rows_candidate)
        self.assertEqual(result["games_per_checkpoint"], 120)
        self.assertTrue(result["promotion_gate"]["passed"])
        self.assertGreater(result["paired_bootstrap_95_interval"][0], 0)

    def test_plan_is_local_and_pins_runtime(self) -> None:
        result = plan()
        self.assertFalse(result["cloud_resource_created"])
        self.assertEqual(result["specs"]["dev"]["games_per_checkpoint"], 20)
        self.assertEqual(result["specs"]["confirm"]["games_per_checkpoint"], 120)
        self.assertEqual(len(result["runtime_sha256"]), 64)

    def test_isolated_staged_runtime_imports_and_plays(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-v14-test-") as directory:
            root = stage_runtime(directory)
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{root}:{root}/physics_v2"
            env["NUMBA_CACHE_DIR"] = str(root / "numba-cache")
            script = (
                "from decision_probe_game_gate_v14.harness import play_game; "
                "from decision_probe_game_gate_v14.openings import identities; "
                "kind,seed=identities('dev')[0]; "
                "score,row=play_game(kind,seed,0,lambda m:('{}',{}),lambda t,o:'{}'); "
                "print(score,row['ending'],row['actor_calls'])"
            )
            python = Path(__file__).resolve().parents[1] / ".venv/bin/python"
            completed = subprocess.run([str(python), "-c", script], cwd=root,
                                       env=env, text=True, capture_output=True,
                                       timeout=60, check=True)
            self.assertEqual(completed.stdout.strip(), "0.0 invalid_actor_shot 3")

    def test_budget_uses_posted_dev_cost_before_confirm(self) -> None:
        by_id = {HISTORICAL_EVAL_IDS[0]: 8.0,
                 HISTORICAL_EVAL_IDS[1]: 10.0,
                 "dev-base": 5.0, "dev-candidate": 5.0}
        saved = {"evals": {"dev": {"baseline": "dev-base",
                                     "candidate": "dev-candidate"}}}
        with patch("decision_probe_game_gate_v14_run.posted_costs",
                   return_value=(480.0, by_id)):
            result = budget_gate(object(), saved, stage="confirm")
            self.assertEqual(result["same_protocol_games_stage_allowance"], 240)
            self.assertEqual(result["posted_dev_per_game_usd"], 0.25)
            self.assertEqual(result["projected_future_usd"], 190.23)
            self.assertTrue(result["passes"])
        with patch("decision_probe_game_gate_v14_run.posted_costs",
                   return_value=(600.0, by_id)):
            with self.assertRaisesRegex(RuntimeError, "budget failed"):
                budget_gate(object(), saved, stage="confirm")
        with patch("decision_probe_game_gate_v14_run.posted_costs",
                   return_value=(480.0, by_id)):
            with self.assertRaisesRegex(RuntimeError, "pilot bill"):
                budget_gate(object(), saved | {"candidate_training_id": "unposted-pilot"},
                            stage="dev")

    def test_diagnostics_require_a_played_physical_shot(self) -> None:
        result = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                 reward=0.0, failure=None, trajectory_id="actor")
        report = SimpleNamespace(failure=None, base_model_slug=MODEL, tasks=[result])
        actor = SimpleNamespace(reward_components=[SimpleNamespace(
            explanation=json.dumps({"fixed_trajectory_id": "fixed"}))])
        client = SimpleNamespace(
            diagnostics=SimpleNamespace(
                get_status=lambda did: SimpleNamespace(status="completed"),
                get_diagnostics=lambda did: report),
            trajectories=SimpleNamespace(
                retrieve=lambda tid, **kwargs: actor if tid == "actor" else object()))
        saved = {"diagnostics": {f"{kind}-{seat}": {"id": f"{kind}-{seat}"}
                                 for kind, _, seat in DIAGNOSTICS}}
        with patch("decision_probe_game_gate_v14_run.audit_case",
                   return_value={"shots": 0}):
            with self.assertRaisesRegex(RuntimeError, "no guarded physical shot"):
                require_diagnostics(client, saved)
        with patch("decision_probe_game_gate_v14_run.audit_case",
                   return_value={"shots": 1}) as audited:
            require_diagnostics(client, saved)
            self.assertEqual(audited.call_count, len(DIAGNOSTICS))


if __name__ == "__main__":
    unittest.main()
