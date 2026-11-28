"""Replay native actor/opponent transcripts and compare paired game outcomes."""

from __future__ import annotations

import json
import math
import random
from collections import Counter

from decision_probe_game_gate_v14.harness import (MAX_SHOTS, REWARD_NAME, VERSION,
                                                   play_game)
from decision_probe_game_gate_v14.openings import (KINDS, identities,
                                                    load_opening)
from decision_v12.probe import PROTOCOL_ID
from physics_v3.prompt import SYSTEM_PROMPT


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value):
        raise RuntimeError(f"{label} must be finite")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    messages = getattr(step, "messages", None)
    if not isinstance(messages, list):
        raise RuntimeError("Native step lacks message transcript")
    result = []
    for message in messages:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise RuntimeError("Native step contains an invalid message")
        result.append({"role": role, "content": content})
    return result


def audit_case(item: object, actor: object, fixed: object, *,
               stage: str, kind: str, seed: int, seat: int) -> dict:
    """Strictly replay both native trajectories through the full guarded game."""
    native_reward = _number(getattr(item, "reward", None), "native game reward")
    if native_reward not in (0.0, 0.5, 1.0):
        raise RuntimeError("Game reward is outside win/draw/loss")
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            actor.reward != native_reward or
            fixed.status != "completed" or fixed.termination_reason != "ENV_DONE"):
        raise RuntimeError("A native game trajectory did not finish cleanly")
    components = actor.reward_components or []
    if len(components) != 1 or components[0].name != REWARD_NAME or \
            _number(components[0].value, "reward component") != native_reward or \
            _number(components[0].weight, "reward weight") != 1.0:
        raise RuntimeError("Native full-game reward component is missing or changed")
    try:
        explanation = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native game explanation is malformed") from exc
    opening = load_opening(kind, seed)
    if (explanation.get("version") != VERSION or
            explanation.get("protocol_id") != PROTOCOL_ID or
            (explanation.get("kind"), explanation.get("seed"),
             explanation.get("actor_seat")) != (kind, seed, seat) or
            explanation.get("opening") != opening["opening"] or
            explanation.get("opening_sha256") != opening["state_sha256"] or
            explanation.get("geometry_sha256") != opening["geometry_sha256"] or
            explanation.get("actor_trajectory_id") != item.trajectory_id or
            explanation.get("fixed_trajectory_id") in (None, item.trajectory_id)):
        raise RuntimeError("Game identity, opening, or trajectory lineage differs")
    if not isinstance(explanation.get("moves"), list):
        raise RuntimeError("Native game timeline is missing")
    if (actor.num_steps != len(actor.steps or []) or
            fixed.num_steps != len(fixed.steps or []) or
            actor.num_steps != 3 * explanation.get("actor_turns", -1) or
            fixed.num_steps != explanation.get("fixed_calls")):
        raise RuntimeError("Native model step counts differ from two-probe game turns")
    actor_steps = iter(actor.steps or [])
    fixed_steps = iter(fixed.steps or [])
    consumed_actor = 0
    consumed_fixed = 0

    def actor_reply(messages: list[dict[str, str]]) -> tuple[str, dict]:
        nonlocal consumed_actor
        step = next(actor_steps)
        actual = _messages(step)
        if len(actual) != len(messages) + 1 or actual[:-1] != messages or \
                actual[-1]["role"] != "assistant":
            raise RuntimeError("Native actor dialogue differs from playable ProbeSession")
        consumed_actor += 1
        return actual[-1]["content"], {"prompt_tokens": 0,
                                       "completion_tokens": 0}

    def fixed_reply(task: dict, observation: str) -> str:
        nonlocal consumed_fixed
        del task
        step = next(fixed_steps)
        actual = _messages(step)
        expected = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": observation}]
        if len(actual) != 3 or actual[:-1] != expected or \
                actual[-1]["role"] != "assistant":
            raise RuntimeError("Frozen step49 one-shot transcript differs")
        consumed_fixed += 1
        return actual[-1]["content"]

    try:
        replay_reward, replay = play_game(kind, seed, seat, actor_reply,
                                          fixed_reply)
    except StopIteration as exc:
        raise RuntimeError("Native game transcript ended before terminal state") from exc
    if (consumed_actor != actor.num_steps or consumed_fixed != fixed.num_steps or
            replay_reward != native_reward):
        raise RuntimeError("Native steps or winner differ from guarded replay")
    # Token totals are returned by the API, and are not in step.messages.
    for key in ("actor_prompt_tokens_reported", "actor_completion_tokens_reported"):
        value = explanation.pop(key, None)
        if type(value) is not int or value < 0:
            raise RuntimeError(f"Invalid native {key}")
        replay.pop(key)
    fixed_tid = explanation.pop("fixed_trajectory_id")
    fixed_usage = explanation.pop("fixed_usage", None)
    if (not isinstance(fixed_usage, dict) or
            fixed_usage.get("calls") != consumed_fixed or
            type(fixed_usage.get("usage_reported_calls")) is not int or
            not 0 <= fixed_usage["usage_reported_calls"] <= consumed_fixed):
        raise RuntimeError("Frozen opponent usage differs from its native steps")
    for name in ("prompt_tokens_when_reported", "completion_tokens_when_reported"):
        if type(fixed_usage.get(name)) is not int or fixed_usage[name] < 0:
            raise RuntimeError("Frozen opponent token usage is malformed")
    explanation.pop("actor_trajectory_id")
    if explanation != replay:
        raise RuntimeError("Native full-game timeline differs from guarded replay")
    if (replay["attempts"] > MAX_SHOTS or
            replay["actor_calls"] != 3 * replay["actor_turns"] or
            replay["attempts"] != replay["actor_turns"] + replay["fixed_calls"] or
            replay["shots"] not in (replay["attempts"], replay["attempts"] - 1) or
            replay["winner"] not in (0, 1, None) or
            replay["groups"] not in (["open", "open"], ["solids", "stripes"],
                                     ["stripes", "solids"])):
        raise RuntimeError("Native game counters or assignments are impossible")
    if replay["ending"] == "shot_limit":
        if replay["winner"] is not None or replay["attempts"] != MAX_SHOTS:
            raise RuntimeError("Shot-limit draw ended early")
    elif replay["ending"] == "eight_ball":
        terminal = replay["terminal_shot"]
        if (not isinstance(terminal, dict) or "8" not in terminal["pocketed"] or
                replay["winner"] != (1 - terminal["player"] if terminal["foul"]
                                     else terminal["player"])):
            raise RuntimeError("Terminal 8-ball winner differs from native foul")
    elif replay["ending"] not in ("invalid_actor_shot", "invalid_fixed_shot") or \
            replay["winner"] is None or replay["shots"] != replay["attempts"] - 1:
        raise RuntimeError("Invalid-shot forfeit does not match native game")
    return {"stage": stage, "kind": kind, "seed": seed, "seat": seat,
            "reward": native_reward, "winner": replay["winner"],
            "ending": replay["ending"], "shots": replay["shots"],
            "actor_turns": replay["actor_turns"],
            "actor_calls": replay["actor_calls"],
            "fixed_calls": replay["fixed_calls"],
            "actor_fouls": replay["actor_fouls"],
            "fixed_fouls": replay["fixed_fouls"],
            "actor_called_pots": replay["actor_called_pots"],
            "fixed_called_pots": replay["fixed_called_pots"],
            "actor_trajectory_id": item.trajectory_id,
            "fixed_trajectory_id": fixed_tid}


def _interval(values: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                     for _ in range(20_000))
    return [round(samples[500], 4), round(samples[19499], 4)]


def summarize_pair(stage: str, baseline: list[dict], candidate: list[dict]) -> dict:
    expected = {(kind, seed, seat) for kind, seed in identities(stage)
                for seat in (0, 1)}
    def index(rows: list[dict]) -> dict[tuple[str, int, int], dict]:
        result = {}
        for row in rows:
            key = row.get("kind"), row.get("seed"), row.get("seat")
            if key not in expected or key in result or row.get("stage") != stage or \
                    row.get("reward") not in (0.0, 0.5, 1.0):
                raise RuntimeError("Missing, duplicated, or wrong native game identity")
            result[key] = row
        if set(result) != expected:
            raise RuntimeError("Paired game manifest is incomplete")
        return result
    base, cand = index(baseline), index(candidate)
    cohorts = {}
    all_pairs = []
    for kind in KINDS:
        keys = [(kind, seed, seat) for this_kind, seed in identities(stage)
                if this_kind == kind for seat in (0, 1)]
        rack_deltas = [(sum(cand[kind, seed, seat]["reward"] -
                            base[kind, seed, seat]["reward"] for seat in (0, 1)) / 2)
                       for this_kind, seed in identities(stage) if this_kind == kind]
        all_pairs.extend(rack_deltas)
        cohorts[kind] = {
            "racks": len(rack_deltas), "games_per_checkpoint": len(keys),
            "baseline_score": round(sum(base[key]["reward"] for key in keys) / len(keys), 4),
            "candidate_score": round(sum(cand[key]["reward"] for key in keys) / len(keys), 4),
            "paired_delta": round(sum(rack_deltas) / len(rack_deltas), 4),
            "paired_bootstrap_95_interval": _interval(rack_deltas, 14001 + KINDS.index(kind)),
            "seat_delta": {str(seat): round(sum(cand[key]["reward"] -
                                               base[key]["reward"] for key in keys
                                               if key[2] == seat) / (len(keys) / 2), 4)
                           for seat in (0, 1)},
            "baseline_endings": dict(Counter(base[key]["ending"] for key in keys)),
            "candidate_endings": dict(Counter(cand[key]["ending"] for key in keys)),
        }
    base_invalid = sum(row["ending"] == "invalid_actor_shot" for row in base.values())
    cand_invalid = sum(row["ending"] == "invalid_actor_shot" for row in cand.values())
    result = {
        "stage": stage, "racks": len(identities(stage)),
        "games_per_checkpoint": len(expected),
        "baseline_score": round(sum(row["reward"] for row in base.values()) / len(base), 4),
        "candidate_score": round(sum(row["reward"] for row in cand.values()) / len(cand), 4),
        "paired_delta": round(sum(all_pairs) / len(all_pairs), 4),
        "paired_bootstrap_95_interval": _interval(all_pairs, 14014),
        "baseline_invalid_actor_shots": base_invalid,
        "candidate_invalid_actor_shots": cand_invalid,
        "cohorts": cohorts,
    }
    if stage == "dev":
        criteria = {
            "candidate_within_0_10_of_baseline": result["paired_delta"] >= -0.10,
            "no_more_than_one_extra_invalid_final": cand_invalid <= base_invalid + 1,
        }
        label = "development_screen"
    else:
        criteria = {
            "positive_95_percent_paired_lower_bound":
                result["paired_bootstrap_95_interval"][0] > 0,
            "nonnegative_post_and_break_delta":
                all(cohorts[kind]["paired_delta"] >= 0 for kind in KINDS),
            "nonnegative_both_seat_delta":
                all(cohorts[kind]["seat_delta"][str(seat)] >= 0
                    for kind in KINDS for seat in (0, 1)),
            "no_increase_in_invalid_final_shots": cand_invalid <= base_invalid,
        }
        label = "promotion_gate"
    result[label] = {"passed": all(criteria.values()), "criteria": criteria}
    return result
