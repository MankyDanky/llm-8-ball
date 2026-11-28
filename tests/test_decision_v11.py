"""Offline checks for the frozen step-49 one-decision curriculum."""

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
from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from decision_v11.constants import MAX_FOLLOWUP_SHOTS, STEP49_DEPLOYMENT_ID
from decision_v11.harness import (ContinuationLimitExceeded,
                                  ContinuationResult, FrozenResponseError,
                                  continue_game, evaluate_response, run)
from decision_v11.opponent import MeteredFrozenOpponent
from decision_v11.packaging import stage_runtime
from decision_v11.spec import build_spec, task_spec
from league_v4.harness import observation
from league_v4.opponents import Reply
from physics_v3.schema import parse_shot


BAD_SHOT = '{"intent":"pot","angle_deg":90}'


def legal_actor_shot(state: dict) -> str:
    return GuardedSearchOpponent(8)(state, "")


class FrozenDecisionTests(unittest.TestCase):
    def test_first_shot_uses_full_v3_controls_and_guarded_game_play(self) -> None:
        state = load_pilot_state(14, "test")
        raw = json.dumps({
            "intent": "break", "angle_deg": 89.5, "power": 0.84,
            "side_spin": 0.14, "top_spin": -0.11, "elevation_deg": 2.0,
            "cue_x": 0.48, "cue_y": 0.37,
        })
        direct = game_from_state(state)
        parsed = parse_shot(raw, direct.task())
        direct.play(json.dumps({k: v for k, v in parsed.payload.items()
                                if k != "intent"}), include_animation=False)
        with patch("decision_v11.harness.continue_game",
                   return_value=ContinuationResult(0, 0, "eight_ball")):
            result = evaluate_response(raw, state, policy=lambda *_: BAD_SHOT)
        self.assertEqual(result.first_event, direct.last)
        self.assertEqual(result.first_event["action"]["side_spin"], 0.14)
        self.assertEqual(result.first_event["action"]["top_spin"], -0.11)
        self.assertEqual(result.first_event["action"]["elevation_deg"], 2.0)

    def test_invalid_frozen_shot_forfeits_whichever_seat_acts(self) -> None:
        state = load_pilot_state(0, "test")
        for shooter in (0, 1):
            with self.subTest(shooter=shooter):
                game = game_from_state(state)
                game.turn = shooter
                calls = []

                def invalid(task: dict, text: str) -> Reply:
                    calls.append((task.copy(), text))
                    return Reply(BAD_SHOT, "stop")

                result = continue_game(game, policy=invalid, shot_index=7)
                self.assertEqual(result.winner, 1 - shooter)
                self.assertEqual(game.winner, 1 - shooter)
                self.assertEqual(result.ending, "invalid_frozen_shot")
                self.assertEqual(result.shots, 1)
                self.assertIn(f"Match shot 9; you are player {shooter + 1}",
                              calls[0][1])
                self.assertEqual(calls[0][0]["group"], game.groups[shooter])

    def test_every_followup_receives_current_v4_observation(self) -> None:
        state = load_pilot_state(0, "test")
        game = game_from_state(state)
        search = GuardedSearchOpponent(8)
        received = []

        def frozen(task: dict, text: str) -> Reply:
            offset = len(received)
            self.assertEqual(text, observation(game, state["shot_index"] + 1 + offset))
            received.append((game.turn, task["group"], text))
            return Reply(search(task, "") if offset == 0 else BAD_SHOT, "stop")

        result = continue_game(game, policy=frozen,
                               shot_index=state["shot_index"])
        self.assertEqual(len(received), 2)
        self.assertEqual(result.shots, 2)
        self.assertIn("Your group:", received[1][2])
        self.assertIn(f"Match shot {state['shot_index'] + 3}", received[1][2])

    def test_invalid_actor_shot_is_scored_zero_without_frozen_call(self) -> None:
        state = load_pilot_state(0, "test")

        def must_not_call(*_args):
            self.fail("Invalid actor response called the frozen deployment")

        result = evaluate_response(BAD_SHOT, state, policy=must_not_call)
        self.assertEqual((result.reward, result.winner,
                          result.continuation_ending),
                         (0.0, 1 - state["turn"], "invalid_actor_shot"))
        self.assertEqual(result.followup_shots, 0)

    def test_no_search_fallback_and_cap_is_ungraded(self) -> None:
        state = load_pilot_state(0, "test")
        raw = legal_actor_shot(state)
        with self.assertRaises(TypeError):
            evaluate_response(raw, state)
        with self.assertRaises(ContinuationLimitExceeded):
            evaluate_response(raw, state, policy=lambda *_: BAD_SHOT,
                              max_followup_shots=0)
        self.assertEqual(MAX_FOLLOWUP_SHOTS, 79)

    def test_truncated_frozen_reply_and_physics_fault_raise(self) -> None:
        state = load_pilot_state(0, "test")
        game = game_from_state(state)
        with self.assertRaises(FrozenResponseError):
            continue_game(game, policy=lambda *_: Reply("", "length"),
                          shot_index=0)
        raw = legal_actor_shot(state)
        with patch("decision_v11.harness._play_parsed",
                   side_effect=ValueError("physics fault")):
            with self.assertRaisesRegex(ValueError, "physics fault"):
                evaluate_response(raw, state, policy=lambda *_: BAD_SHOT)

    def test_corrupt_successor_is_error_before_frozen_parse(self) -> None:
        state = load_pilot_state(0, "test")
        game = game_from_state(state)
        cue = next(ball for ball in game.balls if ball["id"] == "cue")
        object_ball = next(ball for ball in game.balls if ball["id"] == "1")
        cue.update(x=object_ball["x"], y=object_ball["y"])

        def must_not_call(*_args):
            self.fail("Invalid physics state was sent to frozen deployment")

        with self.assertRaisesRegex(ValueError, "Overlapping balls"):
            continue_game(game, policy=must_not_call, shot_index=0)

    def test_metered_frozen_call_keeps_current_prompt_and_counts_usage(self) -> None:
        calls = []
        frozen = MeteredFrozenOpponent.__new__(MeteredFrozenOpponent)
        frozen.client = SimpleNamespace(deployments=SimpleNamespace(
            create_chat_completion=lambda *args, **kwargs:
                calls.append((args, kwargs)) or SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=173, completion_tokens=52),
                    choices=[SimpleNamespace(message=SimpleNamespace(content=BAD_SHOT),
                                             finish_reason="stop")],
                )))
        frozen.deployment_id = STEP49_DEPLOYMENT_ID
        frozen.model_slug = "frozen-test-model"
        frozen.tid = "frozen-test-trajectory"
        frozen.calls = frozen.input_tokens = frozen.output_tokens = 0
        frozen.usage_seen = 0
        frozen.elapsed_seconds = 0.0
        reply = frozen({}, "live v4 observation")
        self.assertEqual(reply, Reply(BAD_SHOT, "stop"))
        self.assertEqual(calls[0][1]["messages"][1]["content"],
                         "live v4 observation")
        self.assertEqual(calls[0][1]["max_tokens"], 4096)
        self.assertEqual(calls[0][1]["x_trajectory_id"], "frozen-test-trajectory")
        self.assertEqual(frozen.metrics()["calls"], 1)
        self.assertEqual(frozen.metrics()["prompt_tokens_when_reported"], 173)
        self.assertEqual(frozen.metrics()["completion_tokens_when_reported"], 52)

    def test_managed_call_is_single_actor_call_and_closes_frozen_trajectory(self) -> None:
        state = load_pilot_state(0, "test")
        actor_raw = legal_actor_shot(state)
        policy_calls, rewards, endings, fixed_instances = [], [], [], []

        class FakeFrozen:
            def __init__(self, deployment_id: str, api_key: str):
                self.deployment_id, self.api_key = deployment_id, api_key
                self.calls = 0
                self.closed = []
                fixed_instances.append(self)

            def __call__(self, task: dict, text: str) -> Reply:
                self.calls += 1
                return Reply(BAD_SHOT, "stop")

            def metrics(self) -> dict:
                return {"calls": self.calls, "elapsed_seconds": 0.01,
                        "usage_reported_calls": 0,
                        "prompt_tokens_when_reported": 0,
                        "completion_tokens_when_reported": 0}

            def close(self, *, success: bool) -> None:
                self.closed.append(success)

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:
                policy_calls.append(kw) or SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=actor_raw))]))),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="actor-test"),
                log_reward=lambda *_args, **kwargs: rewards.append(kwargs),
                complete=lambda *_args, **kwargs: endings.append(kwargs["termination_reason"]),
            ),
        )
        with patch("decision_v11.harness.Client", return_value=fake_client), \
             patch("decision_v11.harness.MeteredFrozenOpponent", FakeFrozen), \
             patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "fake-local-secret"}):
            run(0, "test")
        self.assertEqual(len(policy_calls), 1)
        self.assertEqual(policy_calls[0]["model"], "policy")
        self.assertEqual(endings, ["ENV_DONE"])
        self.assertEqual(fixed_instances[0].closed, [True])
        explanation = json.loads(rewards[0]["explanation"])
        self.assertEqual(explanation["frozen_usage"]["calls"], 1)
        self.assertEqual(explanation["frozen_invalid_forfeits"], 1)
        self.assertFalse(explanation["continuation_cap_reached"])

    def test_managed_deployment_error_is_ungraded_and_closes_frozen_error(self) -> None:
        state = load_pilot_state(0, "test")
        actor_raw = legal_actor_shot(state)
        endings, closed = [], []

        class FailedFrozen:
            def __init__(self, *_args):
                pass

            def __call__(self, *_args):
                raise RuntimeError("deployment unavailable")

            def metrics(self):
                return {"calls": 1}

            def close(self, *, success: bool):
                closed.append(success)

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_:
                SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=actor_raw))]))),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="actor-error"),
                log_reward=lambda *_args, **_kwargs: self.fail("Error was graded"),
                complete=lambda *_args, **kwargs: endings.append(kwargs["termination_reason"]),
            ),
        )
        with patch("decision_v11.harness.Client", return_value=fake_client), \
             patch("decision_v11.harness.MeteredFrozenOpponent", FailedFrozen), \
             patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "fake-local-secret"}):
            with self.assertRaisesRegex(RuntimeError, "deployment unavailable"):
                run(0, "test")
        self.assertEqual(endings, ["ERROR"])
        self.assertEqual(closed, [False])

    def test_frozen_close_failure_prevents_native_reward(self) -> None:
        state = load_pilot_state(0, "test")
        actor_raw = legal_actor_shot(state)
        endings = []

        class FailedClose:
            def __init__(self, *_args):
                pass

            def __call__(self, *_args):
                return Reply(BAD_SHOT, "stop")

            def metrics(self):
                return {"calls": 1}

            def close(self, *, success: bool):
                if success:
                    raise RuntimeError("frozen close failed")

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_:
                SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=actor_raw))]))),
            trajectories=SimpleNamespace(
                create=lambda: SimpleNamespace(tid="actor-close-error"),
                log_reward=lambda *_args, **_kwargs: self.fail("Close failure was graded"),
                complete=lambda *_args, **kwargs: endings.append(kwargs["termination_reason"]),
            ),
        )
        with patch("decision_v11.harness.Client", return_value=fake_client), \
             patch("decision_v11.harness.MeteredFrozenOpponent", FailedClose), \
             patch.dict(os.environ, {"POOL_MATCH_ORG_KEY": "fake-local-secret"}):
            with self.assertRaisesRegex(RuntimeError, "frozen close failed"):
                run(0, "test")
        self.assertEqual(endings, ["ERROR"])


class FrozenDecisionPackagingTests(unittest.TestCase):
    def test_spec_secret_pinned_model_and_staged_runtime(self) -> None:
        spec = build_spec()
        self.assertEqual(len(spec.tasks), 825)
        self.assertEqual(len({task.name for task in spec.tasks}), 825)
        self.assertIn(STEP49_DEPLOYMENT_ID, task_spec(0, "test").run_command)
        self.assertIn("POOL_MATCH_ORG_KEY", task_spec(0, "train").env_vars)
        with self.assertRaises(ValueError):
            build_spec(train_count=751)
        with tempfile.TemporaryDirectory() as directory:
            root = stage_runtime(directory)
            self.assertTrue((root / "physics_v8" / "guard.py").is_file())
            self.assertTrue((root / "decision_v11" / "opponent.py").is_file())
            self.assertTrue((root / "decision_v10" / "pilot_selection.json").is_file())
            self.assertTrue((root / "play" / "server.py").is_file())
            env = os.environ | {"PYTHONPATH": f"{root}:{root / 'physics_v2'}"}
            output = subprocess.run(
                [sys.executable, "-c",
                 "from decision_v11.harness import evaluate_response; "
                 "from decision_v10.dataset import load_pilot_state; "
                 "from physics_v2.engine import simulate; "
                 "assert simulate.__module__=='physics_v8.guard'; "
                 "assert load_pilot_state(0,'test')['split']=='test'; "
                 "print('staged-v11-ready')"],
                cwd=root, env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(output.stdout.strip(), "staged-v11-ready")


if __name__ == "__main__":
    unittest.main()
