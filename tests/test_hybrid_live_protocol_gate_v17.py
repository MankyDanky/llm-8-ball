"""Offline checks for the exact browser-policy checkpoint comparison."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from hybrid_live_protocol_gate_v17.harness import (
    CANDIDATE_CHECKPOINT_ID, MAX_TOKENS, REWARD_NAME, VERSION,
    make_game, messages, play_game,
)
from hybrid_live_protocol_gate_v17.openings import (
    EXPECTED_SHA256, audit_prior_openings, game_identities, load_opening, path,
)
from hybrid_live_protocol_gate_v17.packaging import runtime_digest, stage_runtime
from hybrid_live_protocol_gate_v17.report import audit_case, promotion_summary, read_run
from hybrid_live_protocol_gate_v17.spec import OPTIONS, build_spec
from league_v4.harness import observation as v4_observation
from prompt_v14 import observation as v14_observation


ROOT = Path(__file__).resolve().parents[1]


def simple_shot(task: dict, _prompt: str) -> str:
    shot = {"intent": "break" if task["phase"] == "break" else "safety",
            "angle_deg": 90.0, "power": 0.7, "side_spin": 0.0,
            "top_spin": 0.0, "elevation_deg": 0.0}
    if task["placement"] != "none":
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        shot.update(cue_x=cue["x"], cue_y=cue["y"])
    return json.dumps(shot)


def synthetic_rows(stage: str = "confirm") -> list[dict]:
    rows = []
    for kind, seed, seat in game_identities(stage):
        game = make_game(stage, kind, seed)
        rows.append({
            "version": VERSION, "stage": stage, "kind": kind, "seed": seed,
            "actor_seat": seat, "candidate_prompt_mode": "prompt-v14",
            "fixed_prompt_mode": "league-v4", "output_token_cap": MAX_TOKENS,
            "opening_sha256": game.opening_sha256,
            "opening_geometry_sha256": load_opening(stage, kind, seed)["geometry_sha256"],
            "termination_reason": "ENV_DONE", "outcome": 1.0,
            "reward": 0.92, "winner": seat, "ending": "eight_ball",
            "invalid_action": None, "shots": 2, "actor_shots": 1,
            "opponent_shots": 1, "actor_fouls": 0, "opponent_fouls": 0,
            "actor_called_pots": 1, "opponent_called_pots": 0,
        })
    return rows


class LiveProtocolGateTests(unittest.TestCase):
    def test_fresh_frozen_paired_fixtures(self) -> None:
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
            self.assertTrue(all("hybrid_live_protocol_gate_v17.harness"
                                in task.run_command for task in spec.tasks))

    def test_both_policies_have_live_inference_cap(self) -> None:
        self.assertEqual(MAX_TOKENS, 4096)
        self.assertEqual(OPTIONS["max_output_tokens_per_turn"], 4096)
        self.assertEqual(OPTIONS["reasoning_effort"], "off")
        self.assertEqual(OPTIONS["temperature"], 0.0)

    def test_candidate_and_fixed_receive_their_own_exact_prompts(self) -> None:
        for kind, seed in (("post", 4_110_000_000), ("break", 4_120_000_000)):
            for seat in (0, 1):
                received = {"actor": [], "fixed": []}

                def actor(task: dict, prompt: str) -> str:
                    received["actor"].append(prompt)
                    return simple_shot(task, prompt)

                def fixed(task: dict, prompt: str) -> str:
                    received["fixed"].append(prompt)
                    return simple_shot(task, prompt)

                result, summary = play_game("dev", kind, seed, seat,
                                            actor, fixed, max_shots=1)
                game = make_game("dev", kind, seed)
                self.assertEqual(result.termination_reason, "ENV_DONE")
                self.assertEqual(len(summary["history"]), 1)
                expected = (v14_observation(game, 0) if seat == 0 else
                            v4_observation(game, 0))
                actual = received["actor"] if seat == 0 else received["fixed"]
                self.assertEqual(actual, [expected])
                self.assertEqual(summary["candidate_prompt_mode"], "prompt-v14")
                self.assertEqual(summary["fixed_prompt_mode"], "league-v4")
                self.assertEqual(summary["output_token_cap"], 4096)
                hashes = summary["actor_prompt_sha256"] + summary["fixed_prompt_sha256"]
                self.assertEqual(hashes, [hashlib.sha256(expected.encode()).hexdigest()])
        post = make_game("dev", "post", 4_110_000_000)
        self.assertNotEqual(v14_observation(post, 0), v4_observation(post, 0))

    def test_staged_transition_and_guard_match_live(self) -> None:
        def transition(path: Path) -> str:
            tree = ast.parse(path.read_text())
            game = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                        and node.name == "Game")
            play = next(node for node in game.body if isinstance(node, ast.FunctionDef)
                        and node.name == "play")
            return ast.dump(play, include_attributes=False)

        for stage in ("dev", "confirm"):
            with tempfile.TemporaryDirectory() as folder:
                root = stage_runtime(folder, stage=stage)
                self.assertEqual(transition(root / "play" / "server.py"),
                                 transition(ROOT / "play" / "server.py"))
                self.assertFalse((root / "hybrid_live_protocol_gate_v17" /
                                  path("confirm" if stage == "dev" else "dev").name).exists())
                self.assertEqual(len(runtime_digest(root)), 64)
                env = os.environ.copy()
                env["PYTHONPATH"] = f"{root}:{root / 'physics_v2'}"
                script = ("from hybrid_live_protocol_gate_v17.harness import guarded; "
                          "from hybrid_live_protocol_gate_v17.openings import verify_openings; "
                          f"guarded(); assert len(verify_openings('{stage}')) == "
                          f"{4 if stage == 'dev' else 50}*2")
                result = subprocess.run([sys.executable, "-c", script], cwd=root,
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_replay_rejects_fixed_prompt_drift(self) -> None:
        kind, seed, seat = "post", 4_110_000_000, 1
        fixed_prompts = []

        def invalid_fixed(_task: dict, prompt: str) -> str:
            fixed_prompts.append(prompt)
            return "{}"

        result, summary = play_game("dev", kind, seed, seat,
                                    simple_shot, invalid_fixed)
        self.assertEqual(result.outcome, 1.0)
        self.assertEqual(fixed_prompts, [v4_observation(
            make_game("dev", kind, seed), 0)])
        summary["fixed_trajectory_id"] = "fixed-tid"
        step = SimpleNamespace(messages=[SimpleNamespace(**item) for item in
                               messages(fixed_prompts[0]) +
                               [{"role": "assistant", "content": "{}"}]])
        actor = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                task_id="task-id", reward=1.0, num_steps=0,
                                steps=[], reward_components=[SimpleNamespace(
                                    name=REWARD_NAME, value=1.0,
                                    explanation=json.dumps(summary))])
        fixed = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                                num_steps=1, steps=[step])
        client = Mock()
        client.trajectories.retrieve.side_effect = [actor, fixed]
        item = SimpleNamespace(task_id="task-id", trajectory_id="actor-tid", reward=1.0)
        audit_case(client, item, (kind, seed, seat), "dev")
        step.messages[1].content += " changed"
        client.trajectories.retrieve.side_effect = [actor, fixed]
        with self.assertRaisesRegex(RuntimeError, "Fixed native messages differ"):
            audit_case(client, item, (kind, seed, seat), "dev")

    def test_promotion_requires_complete_confirmation_and_no_regression(self) -> None:
        report = promotion_summary(synthetic_rows(), samples=1000)
        self.assertTrue(report["predeclared_checkpoint_promotion_gate"]["passed"])
        with self.assertRaisesRegex(RuntimeError, "every unique game"):
            promotion_summary(synthetic_rows()[:-1], samples=1000)
        rows = synthetic_rows()
        rows[0]["actor_fouls"] = 1
        self.assertFalse(promotion_summary(rows, samples=1000)[
            "predeclared_checkpoint_promotion_gate"]["passed"])
        self.assertFalse(promotion_summary(synthetic_rows("dev"), stage="dev",
                                           samples=1000)[
            "predeclared_checkpoint_promotion_gate"]["passed"])

    def test_wrong_candidate_is_rejected_before_cloud_reads(self) -> None:
        client = Mock()
        with self.assertRaisesRegex(ValueError, "pinned cohort"):
            read_run(client, "bench", "run", stage="confirm",
                     candidate_checkpoint_id="cpt_wrong",
                     expected_runtime_hash="runtime")
        client.evals.runs.retrieve.assert_not_called()
        self.assertTrue(CANDIDATE_CHECKPOINT_ID.startswith("cpt_"))


if __name__ == "__main__":
    unittest.main()
