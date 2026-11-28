"""Offline fixture, prompt, guarded transition, and promotion-gate checks."""

from __future__ import annotations

import hashlib
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hybrid_continuation_gate_v16.harness import (
    MAX_TOKENS, SECRET_NAME, TEMPERATURE, TOP_P, FixedStep49,
    STEP49_CHECKPOINT_ID, STEP49_DEPLOYMENT_ID, messages, play_game, run,
)
from hybrid_continuation_gate_v16.openings import (
    EXPECTED_SHA256, audit_prior_openings, game_identities, load_opening,
    path, verify_openings,
)
from hybrid_continuation_gate_v16.packaging import runtime_digest, stage_runtime
from hybrid_continuation_gate_v16.report import audit_case, promotion_summary, read_run
from hybrid_continuation_gate_v16.spec import OPTIONS, build_spec
from prompt_v14 import observation as v14_observation


def simple_shot(task: dict, _prompt: str) -> str:
    shot = {"intent": "break" if task["phase"] == "break" else "safety",
            "angle_deg": 90.0, "power": 0.7, "side_spin": 0.0,
            "top_spin": 0.0, "elevation_deg": 0.0}
    if task["placement"] != "none":
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        shot.update(cue_x=cue["x"], cue_y=cue["y"])
    return json.dumps(shot)


def synthetic_rows(stage: str = "confirm", *, outcome: float = 1.0) -> list[dict]:
    rows = []
    for kind, seed, seat in game_identities(stage):
        opening = load_opening(stage, kind, seed)
        rows.append({
            "version": "hybrid-continuation-gate-v16", "stage": stage,
            "kind": kind, "seed": seed, "actor_seat": seat,
            "opening_sha256": opening["state_sha256"],
            "opening_geometry_sha256": opening["geometry_sha256"],
            "termination_reason": "ENV_DONE", "outcome": outcome,
            "reward": 0.92 if outcome == 1 else 0.08,
            "winner": seat if outcome == 1 else 1 - seat,
            "ending": "eight_ball", "invalid_action": None,
            "shots": 2, "actor_shots": 1, "opponent_shots": 1,
            "actor_fouls": 0, "opponent_fouls": 0,
            "actor_called_pots": 1, "opponent_called_pots": 0,
        })
    return rows


class HybridContinuationGateTests(unittest.TestCase):
    def test_staged_and_live_game_transition_are_identical(self) -> None:
        root = Path(__file__).resolve().parents[1]

        def transition(path: Path) -> str:
            tree = ast.parse(path.read_text())
            game = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == "Game")
            play = next(node for node in game.body if isinstance(node, ast.FunctionDef)
                        and node.name == "play")
            return ast.dump(play, include_attributes=False)

        self.assertEqual(transition(root / "play" / "server.py"),
                         transition(root / "league_v8" / "frozen" / "play" /
                                    "server.py"))

    def test_frozen_development_and_confirmation_fixtures(self) -> None:
        self.assertEqual(len(verify_openings("dev")), 8)
        self.assertEqual(len(verify_openings("confirm")), 100)
        self.assertGreater(audit_prior_openings(), 1_000)
        for stage, count in (("dev", 16), ("confirm", 200)):
            self.assertEqual(hashlib.sha256(path(stage).read_bytes()).hexdigest(),
                             EXPECTED_SHA256[stage])
            identities = game_identities(stage)
            self.assertEqual(len(identities), count)
            self.assertEqual(len(set(identities)), count)
            self.assertEqual({seat for _, _, seat in identities}, {0, 1})
            self.assertEqual({kind for kind, _, _ in identities}, {"post", "break"})
            spec = build_spec(stage)
            self.assertEqual(len(spec.tasks), count)
            self.assertEqual({task.split for task in spec.tasks}, {"test"})
            self.assertEqual(sum(task.name.endswith("seat-0") for task in spec.tasks), count // 2)
            self.assertEqual(sum(task.name.endswith("seat-1") for task in spec.tasks), count // 2)
            for task in spec.tasks:
                self.assertIn("--actor-seat", task.run_command)
                self.assertEqual(task.env_vars[SECRET_NAME].secret_ref, SECRET_NAME)
        self.assertEqual(OPTIONS["reasoning_effort"], "off")
        self.assertEqual(OPTIONS["temperature"], TEMPERATURE)
        self.assertEqual(OPTIONS["top_p"], TOP_P)
        self.assertEqual(OPTIONS["max_output_tokens_per_turn"], MAX_TOKENS)

    def test_staged_runtime_is_guarded_and_seals_other_cohort(self) -> None:
        for stage, expected in (("dev", 8), ("confirm", 100)):
            with tempfile.TemporaryDirectory() as folder:
                root = stage_runtime(folder, stage=stage)
                self.assertEqual(len(runtime_digest(root)), 64)
                self.assertTrue((root / "hybrid_continuation_gate_v16" /
                                 path(stage).name).is_file())
                other = "confirm" if stage == "dev" else "dev"
                self.assertFalse((root / "hybrid_continuation_gate_v16" /
                                  path(other).name).exists())
                self.assertTrue((root / "prompt_v14" / "advisory.py").is_file())
                self.assertTrue((root / "prompt_v13" / "advisory.py").is_file())
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{root}:{root / 'physics_v2'}"
                script = ("from hybrid_continuation_gate_v16.harness import guarded; "
                          "from hybrid_continuation_gate_v16.openings import verify_openings; "
                          f"guarded(); assert len(verify_openings('{stage}')) == {expected}")
                completed = subprocess.run([sys.executable, "-c", script], cwd=root,
                                           env=env, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_guarded_physical_turns_use_v14_in_both_seats_and_kinds(self) -> None:
        for kind, seed in (("post", 3_810_000_000), ("break", 3_820_000_000)):
            for seat in (0, 1):
                prompts = []

                def shot(task: dict, prompt: str) -> str:
                    prompts.append(prompt)
                    return simple_shot(task, prompt)

                result, summary = play_game("dev", kind, seed, seat,
                                            shot, shot, max_shots=1)
                self.assertEqual(result.termination_reason, "ENV_DONE")
                self.assertEqual(result.ending, "shot_limit")
                self.assertEqual(len(summary["history"]), 1)
                self.assertEqual(len(prompts), 1)
                self.assertEqual(summary["actor_prompt_sha256"] +
                                 summary["fixed_prompt_sha256"],
                                 [hashlib.sha256(prompts[0].encode()).hexdigest()])
                self.assertTrue(summary["opening_sha256"])
                from hybrid_continuation_gate_v16.harness import make_game
                self.assertEqual(prompts[0], v14_observation(make_game(
                    "dev", kind, seed), 0))

    def test_candidate_and_fixed_requests_share_messages_and_options(self) -> None:
        fake_deployment = SimpleNamespace(
            status="DEPLOYED", deployment_id=STEP49_DEPLOYMENT_ID,
            agent_id="agt_3cba480f6c9941af8108360e76ac4be5",
            checkpoint_id=STEP49_CHECKPOINT_ID,
            base_model_slug="Qwen/Qwen3.6-35B-A3B", test_model_slug="frozen-test-model")
        fixed_client = Mock()
        fixed_client.deployments.retrieve.return_value = fake_deployment
        fixed_client.trajectories.create.return_value.tid = "fixed-tid"
        fixed_client.deployments.create_chat_completion.return_value = (
            SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="{}"), finish_reason="stop")]))
        with patch("trajectory.Client", return_value=fixed_client):
            fixed = FixedStep49("local-fake-key")
            fixed({}, "same observation")
            fixed.close(success=True)
        fixed_kwargs = fixed_client.deployments.create_chat_completion.call_args.kwargs
        self.assertEqual(fixed_kwargs["messages"], messages("same observation"))
        self.assertEqual(fixed_kwargs["temperature"], TEMPERATURE)
        self.assertEqual(fixed_kwargs["top_p"], TOP_P)
        self.assertEqual(fixed_kwargs["max_tokens"], MAX_TOKENS)
        self.assertTrue(fixed_kwargs["disable_thinking"])

        actor_client = Mock()
        actor_client.trajectories.create.return_value.tid = "actor-tid"
        actor_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"),
                                     finish_reason="stop")])
        fake_fixed = Mock()
        fake_fixed.tid = "fixed-tid"

        def one_turn(_stage, _kind, _seed, _seat, actor, opponent):
            actor({}, "same observation")
            opponent({}, "same observation")
            result = SimpleNamespace(termination_reason="ENV_DONE", outcome=1.0)
            return result, {"outcome": 1.0}

        with (patch.dict(os.environ, {SECRET_NAME: "local-fake-key"}),
              patch("trajectory.Client", return_value=actor_client),
              patch("hybrid_continuation_gate_v16.harness.FixedStep49",
                    return_value=fake_fixed),
              patch("hybrid_continuation_gate_v16.harness.play_game",
                    side_effect=one_turn)):
            run("dev", "post", 3_810_000_000, 0)
        actor_kwargs = actor_client.chat.completions.create.call_args.kwargs
        self.assertEqual(actor_kwargs["messages"], fixed_kwargs["messages"])
        self.assertEqual(actor_kwargs["temperature"], fixed_kwargs["temperature"])
        self.assertEqual(actor_kwargs["top_p"], fixed_kwargs["top_p"])
        self.assertEqual(actor_kwargs["max_tokens"], fixed_kwargs["max_tokens"])
        self.assertEqual(actor_kwargs["disable_thinking"], fixed_kwargs["disable_thinking"])
        self.assertEqual(actor_kwargs["model"], "policy")
        actor_client.trajectories.log_reward.assert_called_once()
        fake_fixed.close.assert_called_once_with(success=True)

    def test_strict_promotion_gate_requires_complete_strong_confirmation(self) -> None:
        rows = synthetic_rows()
        report = promotion_summary(rows, samples=1000)
        self.assertEqual(report["games"], 200)
        self.assertEqual(report["racks"], 100)
        self.assertTrue(report["predeclared_checkpoint_promotion_gate"]["passed"])
        weak = promotion_summary(synthetic_rows(outcome=0.0), samples=1000)
        self.assertFalse(weak["predeclared_checkpoint_promotion_gate"]["passed"])
        with self.assertRaisesRegex(RuntimeError, "every unique game"):
            promotion_summary(rows[:-1], samples=1000)
        with self.assertRaisesRegex(RuntimeError, "every unique game"):
            promotion_summary(rows[:-1] + [rows[0]], samples=1000)
        rows[0]["termination_reason"] = "ERROR"
        with self.assertRaisesRegex(RuntimeError, "completion"):
            promotion_summary(rows, samples=1000)
        dev = promotion_summary(synthetic_rows("dev"), stage="dev", samples=1000)
        self.assertFalse(dev["predeclared_checkpoint_promotion_gate"]["passed"])

    def test_promotion_blocks_schema_and_foul_regressions(self) -> None:
        rows = synthetic_rows()
        rows[0].update(outcome=0.0, reward=0.08,
                       winner=1 - rows[0]["actor_seat"],
                       ending="invalid_actor_shot", invalid_action="missing angle")
        invalid = promotion_summary(rows, samples=1000)
        self.assertGreater(invalid["candidate_score"], 0.55)
        self.assertEqual(invalid["invalid_actor_shots"], 1)
        self.assertFalse(invalid["predeclared_checkpoint_promotion_gate"]["passed"])

        rows = synthetic_rows()
        rows[0]["actor_fouls"] = 1
        fouls = promotion_summary(rows, samples=1000)
        self.assertGreater(fouls["candidate_foul_rate"], fouls["fixed_foul_rate"])
        self.assertFalse(fouls["predeclared_checkpoint_promotion_gate"]["passed"])

    def test_native_turn_replay_rejects_prompt_drift(self) -> None:
        # Seat 1 watches the frozen player make an invalid first action. This
        # produces a terminal game with one native fixed step and no actor step.
        kind, seed, seat = "post", 3_810_000_000, 1
        saved_prompt = []

        def invalid_fixed(_task: dict, prompt: str) -> str:
            saved_prompt.append(prompt)
            return "{}"

        result, summary = play_game("dev", kind, seed, seat,
                                    simple_shot, invalid_fixed)
        self.assertEqual(result.outcome, 1.0)
        summary["fixed_trajectory_id"] = "fixed-tid"
        step = SimpleNamespace(messages=[
            SimpleNamespace(**item) for item in
            messages(saved_prompt[0]) + [{"role": "assistant", "content": "{}"}]])
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id="task-id", reward=1.0, num_steps=0,
                                steps=[], reward_components=[SimpleNamespace(
                                    name="hybrid_v16_continuation_match_outcome", value=1.0,
                                    explanation=json.dumps(summary))])
        fixed = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                num_steps=1, steps=[step])
        client = Mock()
        client.trajectories.retrieve.side_effect = [actor, fixed]
        item = SimpleNamespace(task_id="task-id", trajectory_id="actor-tid", reward=1.0)
        audited = audit_case(client, item, (kind, seed, seat), "dev")
        self.assertEqual(audited["winner"], seat)
        step.messages[1].content += " altered"
        client.trajectories.retrieve.side_effect = [actor, fixed]
        with self.assertRaisesRegex(RuntimeError, "messages differ"):
            audit_case(client, item, (kind, seed, seat), "dev")

    def test_native_run_audit_rejects_wrong_candidate_or_options_before_replay(self) -> None:
        client = Mock()
        with self.assertRaisesRegex(ValueError, "pinned cohort"):
            read_run(client, "bench-id", "run-id", stage="confirm",
                     candidate_checkpoint_id=STEP49_CHECKPOINT_ID,
                     expected_runtime_hash="runtime-hash")
        client.evals.runs.retrieve.return_value = SimpleNamespace(
            status="completed", agent_id="agt_3cba480f6c9941af8108360e76ac4be5",
            bench_id="bench-id", base_model_slug="Qwen/Qwen3.6-35B-A3B",
            parent_checkpoint_id="wrong-checkpoint", deployment_id=None,
            task_selection=SimpleNamespace(split="test", available_task_count=200,
                                           selected_task_count=200),
            total_rollouts=200, options=SimpleNamespace(**OPTIONS))
        with self.assertRaisesRegex(RuntimeError, "pinned v16 checkpoint"):
            read_run(client, "bench-id", "run-id", stage="confirm",
                     candidate_checkpoint_id="candidate-id",
                     expected_runtime_hash="runtime-hash")
        client.evals.runs.progress.assert_not_called()
        client.evals.runs.retrieve.return_value.parent_checkpoint_id = "candidate-id"
        client.evals.runs.retrieve.return_value.options.temperature = 0.7
        with self.assertRaisesRegex(RuntimeError, "pinned v16 checkpoint"):
            read_run(client, "bench-id", "run-id", stage="confirm",
                     candidate_checkpoint_id="candidate-id",
                     expected_runtime_hash="runtime-hash")
        client.evals.runs.progress.assert_not_called()

    def test_runtime_failure_is_ungraded_and_closes_fixed_trajectory(self) -> None:
        client = Mock()
        client.trajectories.create.return_value.tid = "actor-tid"
        fixed = Mock()
        fixed.tid = "fixed-tid"
        with (patch.dict(os.environ, {SECRET_NAME: "local-fake-key"}),
              patch("trajectory.Client", return_value=client),
              patch("hybrid_continuation_gate_v16.harness.FixedStep49",
                    return_value=fixed),
              patch("hybrid_continuation_gate_v16.harness.play_game",
                    side_effect=RuntimeError("broken physics"))):
            with self.assertRaisesRegex(RuntimeError, "broken physics"):
                run("dev", "post", 3_810_000_000, 0)
        client.trajectories.log_reward.assert_not_called()
        client.trajectories.complete.assert_called_once_with(
            "actor-tid", termination_reason="ERROR")
        fixed.close.assert_called_once_with(success=False)


if __name__ == "__main__":
    unittest.main()
