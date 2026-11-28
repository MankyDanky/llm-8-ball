"""Audit a predeclared physics/search shot-value proxy, without training.

Run: uv run python -m shot_value_audit.audit

The source is the already completed, strictly replayed 15x8 native Trajectory
search24 calibration. Read-only cloud calls fetch model responses; candidate
shots are replayed locally with the same guarded playable physics. The reward
uses only the immediate state and one deterministic search24 successor shot.
It does not read a game winner when computing the proposed reward.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v9.reward import transition_quality
from physics_v3.schema import parse_shot
from play.server import Game
from search_guided_v1_calibrate import local_identity, checked_client


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "search_guided_v1_calibration_report.json"
DESTINATION = Path(__file__).with_name("report.json")
SOURCE_EVAL = "evr_a39d358f39964005bb8c73d4c0692974"
MIN_MATERIAL_SPAN = 0.05
EXPECTED_STATES = 15
EXPECTED_REPEATS = 8


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def action_hash(payload: dict) -> str:
    return hashlib.sha256(canonical(payload).encode()).hexdigest()


def load_source() -> dict:
    local_identity()
    source = json.loads(SOURCE.read_text())
    if (source.get("eval_id") != SOURCE_EVAL or
            source.get("summary", {}).get("native_env_done_rollouts") != 120 or
            len(source.get("cases", [])) != 120 or
            source.get("summary", {}).get("invalid_actor_forfeits") != 0):
        raise RuntimeError("Source is not the pinned, complete native calibration")
    return source


def retrieve_first(case: dict, client: object) -> dict:
    actor = client.trajectories.retrieve(case["trajectory_id"], include_steps=True,
                                         include_reward_components=True)
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            not actor.steps or not actor.reward_components or
            actor.reward != case["reward"]):
        raise RuntimeError("Native trajectory differs from strict source report")
    raw = actor.steps[0].messages[-1].content
    state = load_pilot_state(case["state_id"], "test")
    parsed = parse_shot(raw, game_from_state(state).task())
    if (state["state_sha256"] != case["state_sha256"] or
            action_hash(parsed.payload) != case["first_valid_action_sha256"] or
            float(case["winner"] == state["turn"]) != case["reward"]):
        raise RuntimeError("First actor action, starting state, or winner differs")
    explanation = json.loads(actor.reward_components[0].explanation)
    first_event = explanation["history"][0]
    if first_event["player"] != state["turn"]:
        raise RuntimeError("First shot was not made by the actor")
    return {"state_id": case["state_id"], "repeat_id": case["repeat_id"],
            "scenario": case["scenario"], "state_sha256": state["state_sha256"],
            "trajectory_id": case["trajectory_id"], "reward": case["reward"],
            "raw": raw, "action": canonical(parsed.payload),
            "first_event": first_event}


def score_action(row: dict) -> dict:
    """Score one exact native first action, without reading its later winner."""
    if (getattr(Game.play.__globals__["simulate"], "__module__", None)
            != "physics_v8.guard" or
            getattr(Game.play.__globals__["score"], "__module__", None)
            != "physics_v8.guard"):
        raise RuntimeError("Shot-value audit requires guarded playable physics")
    state = load_pilot_state(row["state_id"], "test")
    game = game_from_state(state)
    before = game.task()
    parsed = parse_shot(row["raw"], before)
    if canonical(parsed.payload) != row["action"]:
        raise RuntimeError("Replayed shot differs from native action")
    game.play(canonical({k: v for k, v in parsed.payload.items() if k != "intent"}),
              include_animation=False)
    if canonical(game.last) != canonical(row["first_event"]):
        raise RuntimeError("First guarded physics event differs from native event")
    event = game.last
    immediate, details = transition_quality(before, game, event, parsed.intent)

    if game.winner is not None:
        search_reply = None
        search_value = 1.0 if game.winner == state["turn"] else 0.0
        score = search_value
    elif event["foul"]:
        # Keep a foul at zero even if the fixed policy would subsequently
        # rescue this position; RL must not learn to award ball in hand.
        search_reply = None
        search_value = 0.0
        score = 0.0
    else:
        successor_seat = game.turn
        search_reply = GuardedSearchOpponent(24)(game.task())
        next_action = parse_shot(search_reply, game.task())
        game.play(canonical({k: v for k, v in next_action.payload.items()
                             if k != "intent"}), include_animation=False)
        next_event = game.last
        # A deterministic one-step best-shot probe of the next player. A
        # retained actor turn benefits from an available pot; an opponent pot
        # makes a safety or missed call worse. Search is private grader work.
        search_success = (0.7 * float(next_event["called_pot"] and
                                      not next_event["foul"])
                          + 0.3 * float(not next_event["foul"]))
        search_value = (search_success if successor_seat == state["turn"]
                        else 1.0 - search_success)
        score = 0.7 * immediate + 0.3 * search_value
    if not all(math.isfinite(x) and 0 <= x <= 1
               for x in (immediate, search_value, score)):
        raise RuntimeError("Shot-value proxy is outside [0,1]")
    return {"state_id": row["state_id"], "action": row["action"],
            "transition_quality": round(immediate, 6),
            "search_next_value": round(search_value, 6),
            "shot_value": round(score, 6),
            "first_kind": details["kind"],
            "next_seat": None if search_reply is None else successor_seat}


def summarize(rows: list[dict], scored: list[dict]) -> dict:
    scores = {(r["state_id"], r["action"]): r for r in scored}
    by_state: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["state_id"], row["action"])
        if key not in scores:
            raise RuntimeError("Missing shot-value result")
        by_state[row["state_id"]][row["action"]].append(row["reward"])
    if (set(by_state) != set(range(EXPECTED_STATES)) or len(rows) != 120 or
            any(sum(map(len, actions.values())) != EXPECTED_REPEATS
                for actions in by_state.values())):
        raise RuntimeError("Incomplete state/action source")
    measures = ("transition_quality", "search_next_value", "shot_value")
    per_state = []
    agreement = {name: {"concordant": 0, "discordant": 0, "tied": 0}
                 for name in measures}
    for state_id, actions in sorted(by_state.items()):
        identities = [(state_id, action) for action in actions]
        spans = {}
        for name in measures:
            values = [scores[key][name] for key in identities]
            spans[name] = round(max(values) - min(values), 6) if len(values) >= 2 else 0.0
        for i, key_a in enumerate(identities):
            for key_b in identities[i + 1:]:
                rate_a, rate_b = mean(actions[key_a[1]]), mean(actions[key_b[1]])
                if rate_a == rate_b:
                    continue
                for name in measures:
                    diff = (scores[key_a][name] - scores[key_b][name]) * (rate_a - rate_b)
                    bucket = "concordant" if diff > 1e-9 else "discordant" if diff < -1e-9 else "tied"
                    agreement[name][bucket] += 1
        per_state.append({"state_id": state_id,
                          "scenario": next(row["scenario"] for row in rows
                                           if row["state_id"] == state_id),
                          "unique_valid_actions": len(actions),
                          "mean_win_reward": round(mean(v for values in actions.values()
                                                        for v in values), 6),
                          "spans": spans})
    metrics = {}
    for name in measures:
        spans = [r["spans"][name] for r in per_state]
        counts = agreement[name]
        total = sum(counts.values())
        metrics[name] = {"states_with_span_at_least_0_05": sum(s >= MIN_MATERIAL_SPAN for s in spans),
                         "mean_within_state_span": round(mean(spans), 6),
                         "distinct_action_outcome_ordering": counts | {
                             "tie_half_agreement": round((counts["concordant"] +
                                                           counts["tied"] / 2) / total, 6)
                             if total else None}}
    return {"source_native_games": len(rows), "states": len(by_state),
            "unique_valid_state_actions": len(scored),
            "material_span_threshold": MIN_MATERIAL_SPAN,
            "formula": "foul=0; terminal win/loss=1/0; otherwise 0.7*transition_quality + 0.3*one_step_search24_success_from_successor",
            "metrics": metrics, "per_state": per_state,
            "passes_8_of_15_shot_value_spread":
                metrics["shot_value"]["states_with_span_at_least_0_05"] >= 8}


def main() -> None:
    source = load_source()
    client = checked_client()
    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(lambda case: retrieve_first(case, client),
                                 source["cases"]))
    unique = {}
    for row in rows:
        key = (row["state_id"], row["action"])
        if key in unique and canonical(unique[key]["first_event"]) != canonical(row["first_event"]):
            raise RuntimeError("Same first action changed guarded physics event")
        unique.setdefault(key, row)
    scored = [score_action(row) for row in unique.values()]
    report = {"version": "search-guided-shot-value-offline-v1",
              "source_eval_id": SOURCE_EVAL, "source_bench_id": source["bench_id"],
              "source_checkpoint_id": source["checkpoint_id"],
              "causality": "Reward reads first shot and deterministic successor search only; terminal outcome is analysis-only.",
              **summarize(rows, scored),
              "actions": [{"state_id": r["state_id"],
                           "action_sha256": hashlib.sha256(r["action"].encode()).hexdigest(),
                           "first_kind": r["first_kind"],
                           "transition_quality": r["transition_quality"],
                           "search_next_value": r["search_next_value"],
                           "shot_value": r["shot_value"]} for r in scored]}
    if DESTINATION.exists() and DESTINATION.read_text() != json.dumps(report, indent=2, sort_keys=True) + "\n":
        raise RuntimeError("Existing shot-value report differs")
    DESTINATION.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(DESTINATION), "metrics": report["metrics"],
                      "passes": report["passes_8_of_15_shot_value_spread"]}, indent=2))


if __name__ == "__main__":
    main()
