"""Offline checks for the dense frozen-continuation decision prototype."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import _play_parsed, game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from decision_v11.constants import MAX_FOLLOWUP_SHOTS, STEP49_DEPLOYMENT_ID
from decision_v11.harness import ContinuationLimitExceeded, ContinuationResult
from decision_v12.harness import REWARD_NAME, evaluate_response, run
from decision_v12.packaging import stage_runtime
from decision_v12.reward import first_shot_quality, score_decision
from decision_v12.spec import SPEC_NAME, build_spec, task_spec
from league_v4.harness import observation
from league_v4.opponents import Reply
from league_v9.reward import transition_quality
from physics_v3.schema import parse_shot


BAD_SHOT = '{"intent":"pot","angle_deg":90}'


def legal_actor_shot(state: dict) -> str:
    return GuardedSearchOpponent(8)(state, "")


class DenseDecisionRewardTests(unittest.TestCase):
    def test_reward_algebra_and_terminal_overrides(self) -> None:
        event = {"foul": False, "pocketed": [], "player": 0}
        game = SimpleNamespace(winner=None)
        with patch("decision_v12.reward.transition_quality",
                   return_value=(0.64, {"kind": "legal_safety"})) as proxy:
            quality, details = first_shot_quality(
                {"phase": "regular"}, game, event, "safety")
        self.assertEqual((quality, details["kind"]), (0.64, "legal_safety"))
        proxy.assert_called_once()
        loss, loss_details = score_decision(
            outcome=0.0, first_event=event, immediate_quality=quality,
            quality_details=details)
        win, win_details = score_decision(
            outcome=1.0, first_event=event, immediate_quality=quality,
            quality_details=details)
        self.assertEqual((loss, win), (0.16, 0.91))
        self.assertEqual(loss_details["continuation_outcome"], 0.0)
        self.assertEqual(win_details["immediate_quality"], 0.64)

        foul = {**event, "foul": True}
        with patch("decision_v12.reward.transition_quality",
                   side_effect=AssertionError("foul called proxy")):
            foul_quality, foul_details = first_shot_quality(
                {"phase": "regular"}, game, foul, "safety")
        foul_score, _ = score_decision(
            outcome=1.0, first_event=foul,
            immediate_quality=foul_quality, quality_details=foul_details)
        self.assertEqual(foul_score, 0.0)

        eight = {**event, "pocketed": ["8"]}
        game.winner = 0
        with patch("decision_v12.reward.transition_quality",
                   side_effect=AssertionError("eight called proxy")):
            eight_quality, eight_details = first_shot_quality(
                {"phase": "regular"}, game, eight, "pot")
        eight_score, _ = score_decision(
            outcome=1.0, first_event=eight,
            immediate_quality=eight_quality, quality_details=eight_details)
        self.assertEqual(eight_score, 1.0)
        with self.assertRaisesRegex(ValueError, "must win"):
            score_decision(outcome=0.0, first_event=eight,
                           immediate_quality=eight_quality,
                           quality_details=eight_details)

    def test_invalid_and_real_physical_foul_score_zero(self) -> None:
        state = load_pilot_state(0, "test")
        invalid = evaluate_response(BAD_SHOT, state,
                                    policy=lambda *_: self.fail("frozen called"))
        self.assertEqual((invalid.reward, invalid.followup_shots), (0.0, 0))
        foul_raw = json.dumps({"intent": "safety", "angle_deg": 0,
                               "power": 0.05, "side_spin": 0,
                               "top_spin": 0, "elevation_deg": 0})
        foul = evaluate_response(foul_raw, state, policy=lambda *_: BAD_SHOT)
        self.assertTrue(foul.first_event["foul"])
        self.assertEqual(foul.reward, 0.0)
        self.assertEqual(foul.continuation_outcome, 1.0)
        self.assertEqual(foul.followup_shots, 1)

        eight_state = load_pilot_state(4, "test")
        eight = evaluate_response(
            legal_actor_shot(eight_state), eight_state,
            policy=lambda *_: self.fail("legal eight called frozen deployment"))
        self.assertEqual(eight.first_event["pocketed"], ["8"])
        self.assertFalse(eight.first_event["foul"])
        self.assertEqual((eight.reward, eight.followup_shots), (1.0, 0))

    def test_first_shot_physics_parity_and_quality_timing(self) -> None:
        cases = [
            (0, legal_actor_shot(load_pilot_state(0, "test"))),
            (14, json.dumps({
                "intent": "break", "angle_deg": 89.5, "power": 0.84,
                "side_spin": 0.14, "top_spin": -0.11,
                "elevation_deg": 2.0, "cue_x": 0.48, "cue_y": 0.37,
            })),
        ]
        for task_id, raw in cases:
            with self.subTest(task_id=task_id):
                state = load_pilot_state(task_id, "test")
                direct = game_from_state(state)
                parsed = parse_shot(raw, direct.task())
                direct_event = _play_parsed(direct, parsed)
                expected_quality, _ = transition_quality(
                    state, direct, direct_event, parsed.intent)

                def after_quality(game, **_kwargs):
                    # Poison the table after first-shot quality is computed.
                    # The reward must retain the original successor score.
                    game.balls.clear()
                    game.groups[:] = ["open", "open"]
                    return ContinuationResult(state["turn"], 1, "test_winner")

                with patch("decision_v12.harness.continue_game",
                           side_effect=after_quality):
                    result = evaluate_response(raw, state,
                                               policy=lambda *_: BAD_SHOT)
                self.assertEqual(result.first_event, direct_event)
                self.assertEqual(result.reward_details["immediate_quality"],
                                 expected_quality)
                self.assertEqual(result.reward,
                                 round(0.75 + 0.25 * expected_quality, 6))
                if task_id == 14:
                    self.assertEqual(result.first_event["action"]["side_spin"], 0.14)
                    self.assertEqual(result.first_event["action"]["top_spin"], -0.11)
                    self.assertEqual(result.first_event["action"]["elevation_deg"], 2.0)

    def test_unfinished_continuation_remains_ungraded(self) -> None:
        state = load_pilot_state(0, "test")
        raw = legal_actor_shot(state)
        with self.assertRaises(ContinuationLimitExceeded):
            evaluate_response(raw, state, policy=lambda *_: BAD_SHOT,
                              max_followup_shots=0)
        self.assertEqual(MAX_FOLLOWUP_SHOTS, 79)


class DenseDecisionRuntimeTests(unittest.TestCase):
    def test_managed_trajectory_has_one_actor_call_and_native_reward(self) -> None:
        state = load_pilot_state(0, "test")
        actor_raw = legal_actor_shot(state)
        policy_calls, rewards, endings, frozen_calls, closes = [], [], [], [], []

        class FakeFrozen:
            def __init__(self, deployment_id: str, api_key: str):
                self.deployment_id, self.api_key = deployment_id, api_key

            def __call__(self, task: dict, text: str) -> Reply:
                frozen_calls.append((task, text))
                return Reply(BAD_SHOT, "stop")

            def metrics(self) -> dict:
                return {"calls": len(frozen_calls)}

            def close(self, *, success: bool) -> None:
                closes.append(success)

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:
                policy_calls.append(kw) or SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=actor_raw))]))),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="actor-v12-test"),
                log_reward=lambda *_args, **kwargs: rewards.append(kwargs),
                complete=lambda *_args, **kwargs:
                    endings.append(kwargs["termination_reason"]),
            ),
        )
        with patch("decision_v12.harness.Client", return_value=fake_client), \
             patch("decision_v12.harness.MeteredFrozenOpponent", FakeFrozen), \
             patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "fake-local-secret"}):
            run(0, "test")
        self.assertEqual(len(policy_calls), 1)
        self.assertEqual(policy_calls[0]["model"], "policy")
        self.assertEqual(policy_calls[0]["messages"][1]["content"],
                         observation(game_from_state(state), state["shot_index"]))
        self.assertEqual(len(frozen_calls), 1)
        self.assertEqual(closes, [True])
        self.assertEqual(endings, ["ENV_DONE"])
        self.assertEqual(rewards[0]["name"], REWARD_NAME)
        explanation = json.loads(rewards[0]["explanation"])
        self.assertEqual(explanation["reward"], rewards[0]["value"])
        self.assertEqual(explanation["reward_details"]["kind"], "called_pot")
        self.assertEqual(explanation["frozen_usage"]["calls"], 1)
        self.assertEqual(explanation["followup_shots"], 1)

    def test_spec_and_packaged_runtime(self) -> None:
        spec = build_spec()
        self.assertEqual(spec.name, SPEC_NAME)
        self.assertEqual(len(spec.tasks), 825)
        self.assertIn(STEP49_DEPLOYMENT_ID, task_spec(0, "test").run_command)
        self.assertIn("POOL_MATCH_ORG_KEY", task_spec(0, "train").env_vars)
        with self.assertRaises(ValueError):
            build_spec(train_count=751)
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            for path in ("decision_v12/harness.py", "league_v9/reward.py",
                         "physics_v6/reward.py", "physics_v3/reward.py",
                         "physics_v8/guard.py"):
                self.assertTrue((root / path).is_file(), path)
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            output = subprocess.run(
                [sys.executable, "-c",
                 "from decision_v12.harness import evaluate_response; "
                 "from league_v9.reward import transition_quality; "
                 "from decision_v10.dataset import load_pilot_state; "
                 "from decision_v10.harness import game_from_state, _play_parsed; "
                 "from decision_v10.opponent import GuardedSearchOpponent; "
                 "from physics_v3.schema import parse_shot; "
                 "from physics_v2.engine import simulate; "
                 "assert simulate.__module__=='physics_v8.guard'; "
                 "s=load_pilot_state(0,'test'); "
                 "raw=GuardedSearchOpponent(8)(s,''); "
                 "r=evaluate_response(raw,s,policy=lambda *a:'{\"intent\":\"pot\",\"angle_deg\":90}'); "
                 "g=game_from_state(s); p=parse_shot(raw,g.task()); "
                 "event=_play_parsed(g,p); "
                 "assert r.first_event==event and r.reward_details['kind']=='called_pot'; "
                 "print('staged-v12-ready')"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(output.stdout.strip(), "staged-v12-ready")


if __name__ == "__main__":
    unittest.main()
