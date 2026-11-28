"""Fail-closed native audit for managed two-probe calibration trajectories."""

from __future__ import annotations

import json
import math

from decision_v10.harness import _play_parsed, game_from_state
from decision_v10.reward import score_decision
from decision_v12.probe import PROTOCOL_ID, ProbeSession, _digest, _round_trip
from decision_probe_calibration.harness import REWARD_NAME
from physics_v3.schema import parse_shot


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value):
        raise RuntimeError(f"{label} must be a finite number")
    return float(value)


def _close(left: object, right: object, label: str,
           *, tolerance: float = 1e-6) -> None:
    if abs(_number(left, label) - _number(right, label)) > tolerance:
        raise RuntimeError(f"{label} differs: {left!r} versus {right!r}")


def _messages(step: object) -> list[dict[str, str]]:
    messages = getattr(step, "messages", None)
    if not isinstance(messages, list):
        raise RuntimeError("Actor step is missing messages")
    result = []
    for message in messages:
        role, content = getattr(message, "role", None), getattr(message, "content", None)
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise RuntimeError("Actor step has an unexpected message")
        result.append({"role": role, "content": content})
    return result


def _audit_decision(result: dict, state: dict, raw: str,
                    expected_event: dict | None) -> None:
    if (result.get("task_id") != state["id"] or
            result.get("split") != state["split"] or
            result.get("scenario") != state["scenario"] or
            result.get("state_sha256") != state["state_sha256"] or
            result.get("actor_seat") != state["turn"] or
            result.get("termination_reason") != "ENV_DONE"):
        raise RuntimeError("Decision result has a mismatched pinned identity")
    if result.get("first_event") != expected_event:
        raise RuntimeError("Decision first event differs from guarded replay")
    reward = _number(result.get("reward"), "decision reward")
    if not 0 <= reward <= 1:
        raise RuntimeError("Decision reward is outside [0,1]")
    game = game_from_state(state)
    try:
        parsed = parse_shot(raw, game.task())
    except (ValueError, KeyError, TypeError):
        parsed = None
    if parsed is None:
        if (result.get("schema_valid") is not False or reward != 0 or
                result.get("winner") != 1 - state["turn"] or
                result.get("followup_shots") != 0 or
                result.get("continuation_outcome") != 0 or
                result.get("continuation_ending") != "invalid_actor_shot" or
                result.get("reward_details") != {"kind": "invalid_action"} or
                not isinstance(result.get("invalid_action"), str) or
                result.get("first_event") is not None):
            raise RuntimeError("Invalid actor shot is not consistently scored")
        return
    if result.get("schema_valid") is not True or result.get("invalid_action") is not None:
        raise RuntimeError("Valid actor shot has inconsistent schema status")
    event = _round_trip(_play_parsed(game, parsed))
    if event != expected_event:
        raise RuntimeError("Decision physical event differs from Game.play")
    winner = result.get("winner")
    followup = result.get("followup_shots")
    outcome = result.get("continuation_outcome")
    ending = result.get("continuation_ending")
    if (winner not in (0, 1) or type(followup) is not int or
            not 0 <= followup <= 79 or
            outcome != float(winner == state["turn"]) or
            ending not in {"first_shot_eight_ball", "eight_ball",
                           "invalid_frozen_shot"} or
            (ending == "first_shot_eight_ball") != (followup == 0) or
            bool(result.get("followup_invalid_action")) !=
            (ending == "invalid_frozen_shot")):
        raise RuntimeError("Continuation result is inconsistent or unfinished")
    expected_reward, details = score_decision(
        outcome=outcome, first_event=event,
        first_phase=state["phase"], intent=parsed.intent)
    _close(reward, expected_reward, "decision reward algebra")
    if result.get("reward_details") != details:
        raise RuntimeError("Decision reward details differ from v11 scorer")


def audit_case(item: object, actor: object, frozen: object,
               *, state: dict, state_id: int, repeat_id: int) -> dict:
    """Replay every actor-visible message and compare one native reward."""
    trajectory_id = getattr(item, "trajectory_id", None)
    task_id = getattr(item, "task_id", None)
    if not isinstance(trajectory_id, str) or not trajectory_id:
        raise RuntimeError("Native row lacks a trajectory ID")
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, task_id) or actor.num_steps != 3 or
            len(actor.steps or []) != 3):
        raise RuntimeError(f"{trajectory_id}: actor lacks three native ENV_DONE turns")
    native_reward = _number(item.reward, "native reward")
    _close(actor.reward, native_reward, "actor trajectory reward")
    components = actor.reward_components or []
    if len(components) != 1 or components[0].name != REWARD_NAME:
        raise RuntimeError("Native reward component differs")
    component = components[0]
    _close(component.value, native_reward, "component value")
    _close(component.weight, 1.0, "component weight")
    if component.scaled_value is not None:
        _close(component.scaled_value, native_reward, "scaled component value")
    try:
        explanation = json.loads(component.explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native reward explanation is invalid JSON") from exc
    if (explanation.get("version") != "decision-probe-v2-managed-calibration" or
            explanation.get("protocol_id") != PROTOCOL_ID or
            explanation.get("state_id") != state_id or
            explanation.get("repeat_id") != repeat_id or
            explanation.get("split") != "test" or
            explanation.get("scenario") != state["scenario"] or
            explanation.get("state_sha256") != state["state_sha256"] or
            explanation.get("actor_seat") != state["turn"] or
            explanation.get("actor_trajectory_id") != trajectory_id or
            explanation.get("frozen_trajectory_id") == trajectory_id or
            explanation.get("probe_count") != 2 or
            explanation.get("termination_reason") != "ENV_DONE"):
        raise RuntimeError("Native explanation has a mismatched task identity")
    if (frozen.status != "completed" or
            frozen.termination_reason != "ENV_DONE"):
        raise RuntimeError("Frozen continuation trajectory did not close ENV_DONE")
    session = ProbeSession(state)
    expected_messages = session.initial_messages()
    raw_actions = []
    for turn, step in enumerate(actor.steps):
        actual = _messages(step)
        if (len(actual) != len(expected_messages) + 1 or
                actual[:-1] != expected_messages or
                actual[-1]["role"] != "assistant"):
            raise RuntimeError(f"Actor turn {turn} differs from exact probe dialogue")
        raw = actual[-1]["content"]
        raw_actions.append(raw)
        if turn < 2:
            feedback = session.probe(raw)
            expected_messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content":
                 session.next_user_message(feedback)},
            ])
    probes = explanation.get("probes")
    if not isinstance(probes, list) or len(probes) != 2:
        raise RuntimeError("Explanation lacks two probe records")
    for index, (record, original) in enumerate(zip(probes, session.records)):
        if (record.get("raw") != raw_actions[index] or
                record.get("raw_sha256") != _digest(raw_actions[index]) or
                record.get("feedback") != original.feedback or
                record.get("first_event") != original.first_event or
                record.get("action_sha256") != (
                    _digest(original.first_event["action"])
                    if original.first_event else None) or
                record.get("event_sha256") != (
                    _digest(original.first_event)
                    if original.first_event else None)):
            raise RuntimeError(f"Probe {index + 1} differs from guarded replay")
    final_raw = raw_actions[2]
    if (explanation.get("final_raw") != final_raw or
            explanation.get("final_raw_sha256") != _digest(final_raw)):
        raise RuntimeError("Final raw action differs from native third turn")
    replay_game = game_from_state(state)
    try:
        parsed_final = parse_shot(final_raw, replay_game.task())
    except (ValueError, KeyError, TypeError):
        parsed_final = None
        final_event = None
    else:
        final_event = _round_trip(_play_parsed(replay_game, parsed_final))
    if (explanation.get("final_action_sha256") != (
            _digest(final_event["action"]) if final_event else None) or
            explanation.get("final_event_sha256") != (
                _digest(final_event) if final_event else None)):
        raise RuntimeError("Final event hash differs from guarded replay")
    final_result = explanation.get("final")
    first_result = explanation.get("first_probe_counterfactual")
    if not isinstance(final_result, dict) or not isinstance(first_result, dict):
        raise RuntimeError("Explanation lacks both completed game grades")
    _audit_decision(final_result, state, final_raw, final_event)
    _audit_decision(first_result, state, raw_actions[0],
                    session.records[0].first_event)
    _close(native_reward, final_result["reward"], "native final reward")
    first_reused = explanation.get("first_probe_full_game_reused")
    if type(first_reused) is not bool:
        raise RuntimeError("First-probe reuse status is missing")
    try:
        parsed_first = parse_shot(raw_actions[0], game_from_state(state).task())
    except (ValueError, KeyError, TypeError):
        parsed_first = None
    canonical_same = (parsed_first is not None and parsed_final is not None and
                      parsed_first.payload == parsed_final.payload)
    if first_reused != canonical_same:
        raise RuntimeError("First-probe reuse disagrees with canonical action")
    if first_reused and first_result != final_result:
        raise RuntimeError("Reused first probe differs from final game grade")
    calls = explanation.get("actor_calls")
    if not isinstance(calls, list) or len(calls) != 3:
        raise RuntimeError("Explanation lacks three actor call metrics")
    actor_prompt_tokens = actor_completion_tokens = actor_reported_calls = 0
    for call in calls:
        _number(call.get("elapsed_seconds"), "actor call latency")
        prompt, completion = call.get("prompt_tokens"), call.get("completion_tokens")
        if prompt is None and completion is None:
            continue
        if (type(prompt) is not int or type(completion) is not int or
                prompt < 0 or completion < 0):
            raise RuntimeError("Actor token usage is malformed")
        actor_prompt_tokens += prompt
        actor_completion_tokens += completion
        actor_reported_calls += 1
    actor_move = _number(explanation.get("actor_move_elapsed_seconds"),
                         "actor move latency")
    wall = _number(explanation.get("wall_elapsed_seconds"), "total wall latency")
    if actor_move < 0 or wall < actor_move:
        raise RuntimeError("Actor or wall latency is inconsistent")
    frozen_usage = explanation.get("frozen_usage")
    if not isinstance(frozen_usage, dict):
        raise RuntimeError("Frozen usage is missing")
    frozen_calls = frozen_usage.get("calls")
    frozen_reported = frozen_usage.get("usage_reported_calls")
    expected_frozen_calls = final_result["followup_shots"] + (
        0 if first_reused else first_result["followup_shots"])
    if (type(frozen_calls) is not int or frozen_calls != expected_frozen_calls or
            frozen.num_steps != frozen_calls or
            type(frozen_reported) is not int or
            not 0 <= frozen_reported <= frozen_calls):
        raise RuntimeError("Frozen trajectory length or call count differs")
    for key in ("prompt_tokens_when_reported", "completion_tokens_when_reported"):
        if type(frozen_usage.get(key)) is not int or frozen_usage[key] < 0:
            raise RuntimeError("Frozen token usage is malformed")
    frozen_elapsed = _number(frozen_usage.get("elapsed_seconds"),
                             "frozen latency")
    if frozen_elapsed < 0 or wall + 0.01 < frozen_elapsed:
        raise RuntimeError("Frozen latency exceeds whole rollout")
    return {
        "task_id": task_id, "trajectory_id": trajectory_id,
        "state_id": state_id, "repeat_id": repeat_id,
        "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "probe_raw_sha256": [_digest(raw) for raw in raw_actions[:2]],
        "final_raw_sha256": _digest(final_raw),
        "final_action_sha256": explanation["final_action_sha256"],
        "final_event_sha256": explanation["final_event_sha256"],
        "probe_valid": [record.feedback["schema_valid"]
                        for record in session.records],
        "final_valid": final_result["schema_valid"],
        "final_reward": native_reward,
        "first_probe_reward": first_result["reward"],
        "first_probe_full_game_reused": first_reused,
        "final_winner": final_result["winner"],
        "first_probe_winner": first_result["winner"],
        "actor_move_elapsed_seconds": actor_move,
        "wall_elapsed_seconds": wall,
        "actor_call_latencies_seconds": [call["elapsed_seconds"] for call in calls],
        "actor_usage_reported_calls": actor_reported_calls,
        "actor_prompt_tokens_when_reported": actor_prompt_tokens,
        "actor_completion_tokens_when_reported": actor_completion_tokens,
        "frozen_calls": frozen_calls,
        "frozen_usage_reported_calls": frozen_reported,
        "frozen_prompt_tokens_when_reported":
            frozen_usage["prompt_tokens_when_reported"],
        "frozen_completion_tokens_when_reported":
            frozen_usage["completion_tokens_when_reported"],
        "frozen_elapsed_seconds": frozen_elapsed,
    }
