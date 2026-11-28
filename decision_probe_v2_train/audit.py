"""Native trajectory audit for the exact two-probe, one-game curriculum."""

from __future__ import annotations

import json
import math

from decision_v10.harness import _play_parsed, game_from_state
from decision_v10.reward import score_decision
from decision_v12.probe import PROTOCOL_ID, ProbeSession, _digest, _round_trip
from decision_probe_v2_train.harness import REWARD_NAME, VERSION
from physics_v3.schema import parse_shot


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value):
        raise RuntimeError(f"{label} must be finite")
    return float(value)


def _equal(left: object, right: object, label: str) -> None:
    if abs(_number(left, label) - _number(right, label)) > 1e-6:
        raise RuntimeError(f"{label} differs")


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


def audit_case(item: object, actor: object, frozen: object,
               *, state: dict, task_id: int, split: str) -> dict:
    """Verify transcript, cloned physics, final reward, and one continuation."""
    if split not in ("train", "test") or state["id"] != task_id or state["split"] != split:
        raise RuntimeError("Pinned task identity differs")
    remote_tid = getattr(item, "trajectory_id", None)
    native_reward = _number(getattr(item, "reward", None), "native reward")
    if (not isinstance(remote_tid, str) or not remote_tid or
            actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            actor.num_steps != 3 or len(actor.steps or []) != 3):
        raise RuntimeError("Actor lacks three native completed turns")
    _equal(actor.reward, native_reward, "actor reward")
    components = actor.reward_components or []
    if len(components) != 1 or components[0].name != REWARD_NAME:
        raise RuntimeError("Actor lacks the one expected native reward component")
    component = components[0]
    _equal(component.value, native_reward, "component reward")
    _equal(component.weight, 1.0, "component weight")
    if component.scaled_value is not None:
        _equal(component.scaled_value, native_reward, "scaled component reward")
    try:
        explanation = json.loads(component.explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Reward explanation is invalid JSON") from exc
    if (explanation.get("version") != VERSION or
            explanation.get("protocol_id") != PROTOCOL_ID or
            explanation.get("task_id") != task_id or explanation.get("split") != split or
            explanation.get("scenario") != state["scenario"] or
            explanation.get("state_sha256") != state["state_sha256"] or
            explanation.get("actor_seat") != state["turn"] or
            explanation.get("actor_trajectory_id") != remote_tid or
            explanation.get("frozen_trajectory_id") in (None, remote_tid) or
            explanation.get("probe_count") != 2 or
            explanation.get("first_probe_counterfactual") is not None or
            explanation.get("first_probe_full_game_reused") is not False):
        raise RuntimeError("Native explanation violates one-game task identity")
    if frozen.status != "completed" or frozen.termination_reason != "ENV_DONE":
        raise RuntimeError("Frozen continuation did not close ENV_DONE")

    session = ProbeSession(state)
    expected_messages = session.initial_messages()
    raws = []
    for turn, step in enumerate(actor.steps):
        actual = _messages(step)
        if (len(actual) != len(expected_messages) + 1 or
                actual[:-1] != expected_messages or
                actual[-1]["role"] != "assistant"):
            raise RuntimeError(f"Actor turn {turn} differs from playable probe dialogue")
        raw = actual[-1]["content"]
        raws.append(raw)
        if turn < 2:
            feedback = session.probe(raw)
            expected_messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": session.next_user_message(feedback)},
            ])
    probes = explanation.get("probes")
    if not isinstance(probes, list) or len(probes) != 2:
        raise RuntimeError("Exactly two probe records are required")
    for index, (record, original) in enumerate(zip(probes, session.records)):
        if (record.get("raw") != raws[index] or
                record.get("raw_sha256") != _digest(raws[index]) or
                record.get("feedback") != original.feedback or
                record.get("first_event") != original.first_event or
                record.get("event_sha256") != (
                    _digest(original.first_event) if original.first_event else None) or
                record.get("action_sha256") != (
                    _digest(original.first_event["action"])
                    if original.first_event else None)):
            raise RuntimeError(f"Probe {index + 1} differs from native guarded replay")

    final_raw = raws[2]
    if (explanation.get("final_raw") != final_raw or
            explanation.get("final_raw_sha256") != _digest(final_raw)):
        raise RuntimeError("Final raw shot differs from native third turn")
    game = game_from_state(state)
    try:
        parsed = parse_shot(final_raw, game.task())
    except (ValueError, KeyError, TypeError):
        parsed = None
        event = None
    else:
        event = _round_trip(_play_parsed(game, parsed))
    if (explanation.get("final_action_sha256") !=
            (_digest(event["action"]) if event else None) or
            explanation.get("final_event_sha256") !=
            (_digest(event) if event else None)):
        raise RuntimeError("Final shot differs from native guarded replay")
    final = explanation.get("final")
    if (not isinstance(final, dict) or final.get("task_id") != task_id or
            final.get("split") != split or
            final.get("state_sha256") != state["state_sha256"] or
            final.get("actor_seat") != state["turn"] or
            final.get("termination_reason") != "ENV_DONE" or
            final.get("first_event") != event):
        raise RuntimeError("Final game grade differs from pinned state")
    _equal(final.get("reward"), native_reward, "final native reward")
    if parsed is None:
        if (final.get("schema_valid") is not False or native_reward != 0 or
                final.get("winner") != 1 - state["turn"] or
                final.get("followup_shots") != 0 or
                final.get("continuation_ending") != "invalid_actor_shot"):
            raise RuntimeError("Invalid final shot is not a scored loss")
    else:
        followup = final.get("followup_shots")
        outcome = final.get("continuation_outcome")
        if (final.get("schema_valid") is not True or
                final.get("winner") not in (0, 1) or
                type(followup) is not int or not 0 <= followup <= 79 or
                outcome != float(final["winner"] == state["turn"]) or
                final.get("continuation_ending") not in (
                    "first_shot_eight_ball", "eight_ball", "invalid_frozen_shot")):
            raise RuntimeError("Final continuation is inconsistent or incomplete")
        expected_reward, details = score_decision(
            outcome=outcome, first_event=event,
            first_phase=state["phase"], intent=parsed.intent)
        _equal(native_reward, expected_reward, "v11 reward algebra")
        if final.get("reward_details") != details:
            raise RuntimeError("Final reward details differ from v11")
    calls = explanation.get("actor_calls")
    if not isinstance(calls, list) or len(calls) != 3:
        raise RuntimeError("Exactly three actor call records are required")
    for call in calls:
        if not isinstance(call, dict) or _number(call.get("elapsed_seconds"),
                                                 "actor elapsed") < 0:
            raise RuntimeError("Actor call metric is malformed")
        for name in ("prompt_tokens", "completion_tokens"):
            value = call.get(name)
            if value is not None and (type(value) is not int or value < 0):
                raise RuntimeError("Actor token metric is malformed")
    frozen_usage = explanation.get("frozen_usage")
    if not isinstance(frozen_usage, dict):
        raise RuntimeError("Frozen usage is missing")
    frozen_calls = frozen_usage.get("calls")
    if (type(frozen_calls) is not int or
            frozen_calls != final["followup_shots"] or
            frozen.num_steps != frozen_calls or
            type(frozen_usage.get("usage_reported_calls")) is not int or
            not 0 <= frozen_usage["usage_reported_calls"] <= frozen_calls):
        raise RuntimeError("Frozen calls differ from one final continuation")
    for name in ("prompt_tokens_when_reported", "completion_tokens_when_reported"):
        if type(frozen_usage.get(name)) is not int or frozen_usage[name] < 0:
            raise RuntimeError("Frozen token usage is malformed")
    return {
        "task_id": task_id, "split": split,
        "scenario": state["scenario"],
        "state_sha256": state["state_sha256"],
        "reward": native_reward, "final_valid": final["schema_valid"],
        "final_winner": final["winner"],
        "followup_shots": final["followup_shots"],
        "frozen_calls": frozen_calls,
        "actor_trajectory_id": remote_tid,
        "frozen_trajectory_id": explanation["frozen_trajectory_id"],
    }
