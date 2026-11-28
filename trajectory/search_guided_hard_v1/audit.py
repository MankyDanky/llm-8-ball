"""Replay every native guarded hard-state game and audit reward diversity."""

from __future__ import annotations

import hashlib
import json
import math
from statistics import mean

from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from search_guided_hard_v1.dataset import load_selected_state
from search_guided_hard_v1.spec import REPEATS, STATES, TASK_COUNT
from search_guided_v1.harness import (MAX_SHOTS, REWARD_NAME,
                                      SEARCH_SIMULATIONS, VERSION)


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"{name} is not finite")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    messages = getattr(step, "messages", None)
    if not isinstance(messages, list):
        raise RuntimeError("Native actor step has no messages")
    result = []
    for message in messages:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Native actor message is malformed")
        result.append({"role": role, "content": content})
    return result


def _canonical(value: object) -> object:
    return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _action_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def audit_case(item: object, actor: object, *, state_id: int,
               repeat_id: int | None = None, split: str = "test") -> dict:
    """Check each actor prompt/action and replay all stored game events."""
    if split not in ("train", "test"):
        raise ValueError("Unknown source split")
    state = load_selected_state(state_id, split)
    score = _number(item.reward, "native reward")
    if score not in (0.0, 1.0):
        raise RuntimeError("Native result is not a terminal win or loss")
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            actor.reward != score or actor.num_steps != len(actor.steps or [])):
        raise RuntimeError("Actor lacks a complete native ENV_DONE trajectory")
    components = actor.reward_components or []
    if (len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value, "native component") != score or
            _number(components[0].weight, "component weight") != 1.0):
        raise RuntimeError("Actor lacks exactly one correctly weighted native grade")
    if components[0].scaled_value is not None and \
            _number(components[0].scaled_value, "scaled reward") != score:
        raise RuntimeError("Scaled native reward differs")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Actor has no valid game explanation") from exc
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            saved.get("task_id") != state_id or saved.get("split") != split or
            saved.get("hard_repeat_id") != repeat_id or
            saved.get("hard_source_split") != "train" or
            saved.get("hard_source_pilot_id") != state["source_pilot_id"] or
            saved.get("hard_source_id") != state["source_id"] or
            saved.get("scenario") != state["scenario"] or
            saved.get("state_sha256") != state["state_sha256"] or
            saved.get("actor_seat") != state["turn"] or
            saved.get("search_simulations") != SEARCH_SIMULATIONS):
        raise RuntimeError("Game explanation has the wrong pinned state or identity")
    history = saved.get("history")
    if (not isinstance(history, list) or len(history) > MAX_SHOTS or
            saved.get("shots") != len(history) or
            saved.get("ending") not in ("eight_ball", "invalid_actor_shot") or
            saved.get("winner") not in (0, 1)):
        raise RuntimeError("Native game history or winner is malformed")
    game = game_from_state(state)
    search = GuardedSearchOpponent(SEARCH_SIMULATIONS)
    step_index = 0
    actor_calls = search_calls = 0
    actor_hashes = []
    for event in history:
        if not isinstance(event, dict) or event.get("player") != game.turn:
            raise RuntimeError("Saved game event is out of turn")
        if game.turn == state["turn"]:
            if step_index >= len(actor.steps):
                raise RuntimeError("Missing actor step for played game event")
            shot_number = state["shot_index"] + actor_calls + search_calls
            messages = _messages(actor.steps[step_index])
            expected = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": observation(game, shot_number)},
            ]
            if len(messages) != 3 or messages[:2] != expected or \
                    messages[2]["role"] != "assistant":
                raise RuntimeError("Actor saw a prompt unlike playable league-v4")
            parsed = parse_shot(messages[2]["content"], game.task())
            actor_hashes.append(_action_hash(parsed.payload))
            payload = {key: value for key, value in parsed.payload.items()
                       if key != "intent"}
            step_index += 1
            actor_calls += 1
        else:
            shot_number = state["shot_index"] + actor_calls + search_calls
            generated = search(game.task(), observation(game, shot_number))
            parsed = parse_shot(generated, game.task())
            payload = {key: value for key, value in parsed.payload.items()
                       if key != "intent"}
            if payload != event.get("action"):
                raise RuntimeError("Private search24 action differs from replay")
            search_calls += 1
        if not isinstance(payload, dict):
            raise RuntimeError("Played action is not native v3 JSON")
        game.play(json.dumps(payload, separators=(",", ":")),
                  include_animation=False)
        if _canonical(game.history[-1]) != _canonical(event):
            raise RuntimeError("Saved event differs from guarded physics replay")
    invalid = saved.get("ending") == "invalid_actor_shot"
    if invalid:
        if (game.winner is not None or game.turn != state["turn"] or
                step_index >= len(actor.steps)):
            raise RuntimeError("Invalid actor forfeit is at the wrong turn")
        messages = _messages(actor.steps[step_index])
        shot_number = state["shot_index"] + len(history)
        expected = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation(game, shot_number)},
        ]
        if len(messages) != 3 or messages[:2] != expected or \
                messages[2]["role"] != "assistant":
            raise RuntimeError("Invalid actor final prompt differs")
        try:
            parse_shot(messages[2]["content"], game.task())
        except (ValueError, KeyError, TypeError) as exc:
            if saved.get("invalid_action") != str(exc):
                raise RuntimeError("Invalid actor reason differs from native parse") from exc
        else:
            raise RuntimeError("Native invalid actor reply actually parses")
        game.winner = 1 - game.turn
        step_index += 1
        actor_calls += 1
    elif saved.get("invalid_action") is not None:
        raise RuntimeError("Completed game claims an invalid shot")
    if (step_index != len(actor.steps) or step_index != saved.get("actor_calls") or
            search_calls != saved.get("search_calls") or
            game.winner != saved.get("winner") or
            game.groups != saved.get("groups") or
            score != float(game.winner == state["turn"]) or
            (not invalid and (not history or history[-1]["winner_after"] != game.winner))):
        raise RuntimeError("Replayed game, actor calls, or native grade differs")
    for key, expected in (
        ("actor_fouls", sum(row["foul"] for row in history
                            if row["player"] == state["turn"])),
        ("search_fouls", sum(row["foul"] for row in history
                             if row["player"] != state["turn"])),
        ("actor_called_pots", sum(row["called_pot"] for row in history
                                  if row["player"] == state["turn"])),
        ("search_called_pots", sum(row["called_pot"] for row in history
                                   if row["player"] != state["turn"])),
    ):
        if saved.get(key) != expected:
            raise RuntimeError(f"Native {key} differs from replay")
    return {
        "state_id": state_id, "repeat_id": repeat_id, "split": split,
        "scenario": state["scenario"], "state_sha256": state["state_sha256"],
        "source_pilot_id": state["source_pilot_id"],
        "source_id": state["source_id"], "source_split": "train",
        "trajectory_id": item.trajectory_id,
        "reward": score, "ending": saved["ending"], "invalid_actor": invalid,
        "winner": game.winner, "shots": len(history),
        "actor_calls": actor_calls, "search_calls": search_calls,
        "actor_fouls": saved["actor_fouls"],
        "search_fouls": saved["search_fouls"],
        "first_valid_action_sha256": actor_hashes[0] if actor_hashes else None,
    }


def summarize(cases: list[dict]) -> dict:
    if (len(cases) != TASK_COUNT or
            {(case["state_id"], case["repeat_id"]) for case in cases} !=
            {(i, r) for i in range(STATES) for r in range(REPEATS)}):
        raise RuntimeError("Calibration lacks eight distinct native tasks per state")
    by_state = []
    for state_id in range(STATES):
        group = [row for row in cases if row["state_id"] == state_id]
        valid = [row for row in group if not row["invalid_actor"] and
                 row["first_valid_action_sha256"]]
        by_action: dict[str, set[float]] = {}
        for row in valid:
            by_action.setdefault(row["first_valid_action_sha256"], set()).add(row["reward"])
        outcomes_by_distinct_valid_actions = {outcome for outcomes in by_action.values()
                                              for outcome in outcomes}
        by_state.append({
            "state_id": state_id, "scenario": group[0]["scenario"],
            "valid_games": len(valid), "invalid_games": len(group) - len(valid),
            "wins": sum(row["reward"] == 1 for row in group),
            "losses": sum(row["reward"] == 0 for row in group),
            "unique_valid_first_actions": len(by_action),
            "valid_distinct_action_outcome_variation":
                len(by_action) >= 2 and outcomes_by_distinct_valid_actions == {0.0, 1.0},
        })
    invalid = sum(row["invalid_actor"] for row in cases)
    material = sum(row["valid_distinct_action_outcome_variation"] for row in by_state)
    return {
        "native_env_done_rollouts": len(cases), "states": STATES,
        "repeats_per_state": REPEATS,
        "valid_games": len(cases) - invalid, "invalid_actor_forfeits": invalid,
        "mean_win_reward": round(mean(row["reward"] for row in cases), 6),
        "actor_wins": sum(row["reward"] == 1 for row in cases),
        "actor_losses": sum(row["reward"] == 0 for row in cases),
        "states_with_valid_distinct_action_outcome_variation": material,
        "actor_calls": sum(row["actor_calls"] for row in cases),
        "search_calls": sum(row["search_calls"] for row in cases),
        "total_actor_fouls": sum(row["actor_fouls"] for row in cases),
        "total_search_fouls": sum(row["search_fouls"] for row in cases),
        "per_state": by_state,
        "passes_training_screen": invalid <= 5 and material >= 8,
    }
