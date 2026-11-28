"""Audit native full-game transcripts by replay, then score paired racks."""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

from v19_full_game_eval.harness import (
    GuardedSearch8, MAX_SHOTS, MAX_TOKENS, MODEL, PROJECT_ID, REWARD_NAME,
    SECRET_NAME, PARENT_DEPLOYMENT_ENV, VERSION,
    messages, play_game,
)
from v19_full_game_eval.openings import load_opening
from v19_full_game_eval.spec import (
    SPEC_NAME, evaluation_options, identities, task_spec,
)
from v19_full_game_eval import spec_parent


PAGE_SIZE = 200


def _number(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError("Expected a finite number")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    original = getattr(step, "messages", None)
    if not isinstance(original, list):
        raise RuntimeError("Native model step has no transcript")
    result = []
    for item in original:
        role, content = getattr(item, "role", None), getattr(item, "content", None)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Malformed native message")
        result.append({"role": role, "content": content})
    return result


def _pages(first: object, expected: int) -> list[object]:
    rows = []
    page = first
    cursors = set()
    while True:
        items = page.items
        if len(items) > PAGE_SIZE or len(rows) + len(items) > expected:
            raise RuntimeError("Native listing has too many rows")
        rows.extend(items)
        if not page.has_more:
            break
        cursor = page.next_cursor
        if not cursor or cursor in cursors or not items:
            raise RuntimeError("Native listing has repeated or missing cursor")
        cursors.add(cursor)
        page = page.get_next_page()
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} native rows, got {len(rows)}")
    return rows


def _task_map(client, bench_id: str, stage: str, *,
              parent_deployment_id: str | None = None) -> tuple[dict[str, tuple], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != (spec_parent.SPEC_NAME[stage] if parent_deployment_id else
                     SPEC_NAME[stage]) or client.specs.tasks.list(
            bench_id, split="train", limit=1).items:
        raise RuntimeError("Wrong spec or unexpected training tasks")
    if parent_deployment_id:
        expected = {spec_parent.task_spec(stage, *identity,
                                          parent_deployment_id).name: (*identity, "parent")
                    for identity in spec_parent.identities(stage)}
    else:
        expected = {task_spec(stage, *identity).name: identity
                    for identity in identities(stage)}
    mapping = {}
    runtimes = set()
    tasks = _pages(client.specs.tasks.list(
        bench_id, split="test", limit=PAGE_SIZE), len(expected))
    for item in tasks:
        identity = expected.get(item.label)
        if identity is None or item.task_id in mapping or not item.task_id:
            raise RuntimeError("Unexpected or duplicate cloud task")
        target = (spec_parent.task_spec(stage, *identity[:3], parent_deployment_id)
                  if parent_deployment_id else task_spec(stage, *identity))
        if item.run_command != target.run_command or item.split != "test" or not item.runtime_id:
            raise RuntimeError("Cloud task changed its command, split, or runtime")
        environment = item.env_vars or {}
        fixed = identity[3]
        if fixed in ("step49", "parent"):
            if getattr(environment.get(SECRET_NAME), "secret_ref", None) != SECRET_NAME:
                raise RuntimeError("Cloud task lost the fixed-model secret reference")
            if fixed == "parent" and environment.get(PARENT_DEPLOYMENT_ENV) != parent_deployment_id:
                raise RuntimeError("Cloud parent task changed deployment ID")
        elif environment:
            raise RuntimeError("Cloud search task has unexpected environment")
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    if len(mapping) != len(expected) or len(runtimes) != 1:
        raise RuntimeError("Cloud spec lacks one task per paired game")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("Cloud runtime has no content hash")
    return mapping, runtime[0].content_hash


def audit_case(client, item: object, identity: tuple,
               stage: str) -> dict:
    kind, seed, seat, opponent_kind = identity
    native_reward = _number(item.reward)
    if native_reward not in (0.0, 0.5, 1.0):
        raise RuntimeError("Native reward is not a game outcome")
    actor = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                         include_reward_components=True)
    components = actor.reward_components or []
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            _number(actor.reward) != native_reward or
            actor.num_steps != len(actor.steps or []) or
            len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value) != native_reward):
        raise RuntimeError("Actor's native game is incomplete or changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native game explanation is malformed") from exc
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("stage"), saved.get("kind"), saved.get("seed"),
             saved.get("actor_seat"), saved.get("opponent_kind")) !=
            (stage, kind, seed, seat, opponent_kind)):
        raise RuntimeError("Native game has changed identity")
    actor_steps = iter(actor.steps or [])
    actor_count = 0

    def replay_actor(_task: dict, prompt: str) -> str:
        nonlocal actor_count
        step = next(actor_steps)
        transcript = _messages(step)
        if (len(transcript) != 3 or transcript[:2] != messages(prompt) or
                transcript[2]["role"] != "assistant"):
            raise RuntimeError("Native candidate messages differ from playable prompt")
        actor_count += 1
        return transcript[2]["content"]

    if opponent_kind in ("step49", "parent"):
        fixed_id = saved.get("opponent_trajectory_id")
        if not isinstance(fixed_id, str) or fixed_id == item.trajectory_id:
            raise RuntimeError("Fixed model native trajectory is missing")
        fixed = client.trajectories.retrieve(fixed_id, include_steps=True)
        if (fixed.status != "completed" or fixed.termination_reason != "ENV_DONE" or
                fixed.num_steps != len(fixed.steps or [])):
            raise RuntimeError("Fixed model native trajectory is incomplete")
        fixed_steps = iter(fixed.steps or [])
        fixed_count = 0

        def replay_fixed(_task: dict, prompt: str) -> str:
            nonlocal fixed_count
            step = next(fixed_steps)
            transcript = _messages(step)
            if (len(transcript) != 3 or transcript[:2] != messages(prompt) or
                    transcript[2]["role"] != "assistant"):
                raise RuntimeError("Fixed model messages differ from its live prompt")
            fixed_count += 1
            return transcript[2]["content"]
    else:
        fixed_id = None
        replay_fixed = GuardedSearch8(8)
    try:
        result, replay = play_game(stage, kind, seed, seat, opponent_kind,
                                   replay_actor, replay_fixed)
    except StopIteration as exc:
        raise RuntimeError("Native transcript ended before replayed game") from exc
    if (result.termination_reason != "ENV_DONE" or result.outcome != native_reward or
            actor_count != actor.num_steps or next(actor_steps, None) is not None):
        raise RuntimeError("Candidate native turns or winner differ from replay")
    if opponent_kind in ("step49", "parent") and (
            fixed_count != fixed.num_steps or next(fixed_steps, None) is not None):
        raise RuntimeError("Fixed model native turns differ from replay")
    saved = dict(saved)
    saved.pop("opponent_trajectory_id", None)
    if saved != json.loads(json.dumps(replay)):
        raise RuntimeError("Native game differs from guarded replay")
    opening = load_opening(stage, kind, seed)
    if (replay.get("opening_sha256") != opening["state_sha256"] or
            replay.get("opening_geometry_sha256") != opening["geometry_sha256"] or
            replay.get("output_token_cap") != MAX_TOKENS):
        raise RuntimeError("Replayed opening or inference cap changed")
    return replay | {"actor_trajectory_id": item.trajectory_id,
                     "opponent_trajectory_id": fixed_id}


def _pair_summary(rows: list[dict], stage: str, opponent: str) -> dict:
    subset = [row for row in rows if row["opponent_kind"] == opponent]
    lookup = {(row["kind"], row["seed"], row["actor_seat"]): row for row in subset}
    expected = ({(kind, seed, seat) for kind, seed, seat in
                 spec_parent.identities(stage)} if opponent == "parent" else
                {(kind, seed, seat) for kind, seed, seat, fixed in identities(stage)
                 if fixed == opponent})
    if len(subset) != len(expected) or set(lookup) != expected:
        raise RuntimeError("Missing paired games for opponent")
    racks = sorted({(kind, seed) for kind, seed, _seat in expected})
    scores = [sum(lookup[kind, seed, seat]["outcome"] for seat in (0, 1)) / 2
              for kind, seed in racks]
    point = sum(scores) / len(scores)
    rng = random.Random(20261126)
    draws = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores)
                   for _ in range(10_000))
    interval = [draws[250], draws[9749]]
    seat_scores = {str(seat): sum(lookup[kind, seed, seat]["outcome"]
                                  for kind, seed in racks) / len(racks)
                   for seat in (0, 1)}
    kind_scores = {kind: sum(row["outcome"] for row in subset
                                 if row["kind"] == kind) /
                   sum(row["kind"] == kind for row in subset)
                   for kind in ("post", "break")}
    actor_shots = sum(row["actor_shots"] for row in subset)
    fixed_shots = sum(row["opponent_shots"] for row in subset)
    actor_fouls = sum(row["actor_fouls"] for row in subset)
    fixed_fouls = sum(row["opponent_fouls"] for row in subset)
    if not actor_shots or not fixed_shots:
        raise RuntimeError("Both policies must take shots")
    return {"opponent": opponent, "games": len(subset), "racks": len(racks),
            "candidate_score": round(point, 6),
            "rack_bootstrap_95_interval": [round(x, 6) for x in interval],
            "seat_scores": {k: round(v, 6) for k, v in seat_scores.items()},
            "opening_scores": {k: round(v, 6) for k, v in kind_scores.items()},
            "candidate_wins": sum(row["outcome"] == 1 for row in subset),
            "opponent_wins": sum(row["outcome"] == 0 for row in subset),
            "draws": sum(row["outcome"] == .5 for row in subset),
            "invalid_candidate_shots": sum(row["ending"] == "invalid_actor_shot"
                                           for row in subset),
            "invalid_opponent_shots": sum(row["ending"] == "invalid_opponent_shot"
                                          for row in subset),
            "candidate_shots": actor_shots, "opponent_shots": fixed_shots,
            "candidate_fouls": actor_fouls, "opponent_fouls": fixed_fouls,
            "candidate_foul_rate": round(actor_fouls / actor_shots, 6),
            "opponent_foul_rate": round(fixed_fouls / fixed_shots, 6),
            "shot_limit_draws": sum(row["ending"] == "shot_limit" for row in subset)}


def evaluate_gates(stage: str, summaries: dict[str, dict]) -> dict:
    if set(summaries) == {"parent"}:
        parent = summaries["parent"]
        if stage == "dev":
            checks = {"complete_native_16": parent["games"] == 16,
                      "at_least_parity": parent["candidate_score"] >= .5,
                      "at_most_one_invalid": parent["invalid_candidate_shots"] <= 1}
            return {"screen_passed": all(checks.values()), "checks": checks,
                    "interpretation": "Small direct parent screen only"}
        checks = {
            "complete_native_100": parent["games"] == 100,
            "parent_score_at_least_55pct": parent["candidate_score"] >= .55,
            "parent_paired_lower_95_above_parity":
                parent["rack_bootstrap_95_interval"][0] > .5,
            "parent_both_seats_at_least_parity":
                all(x >= .5 for x in parent["seat_scores"].values()),
            "parent_both_openings_at_least_parity":
                all(x >= .5 for x in parent["opening_scores"].values()),
            "parent_invalid_not_worse": parent["invalid_candidate_shots"] <=
                                         parent["invalid_opponent_shots"],
            "parent_foul_rate_not_worse": parent["candidate_foul_rate"] <=
                                           parent["opponent_foul_rate"],
        }
        return {"parent_improvement_passed": all(checks.values()),
                "checks": checks,
                "interpretation": "Direct paired complete-game improvement over training parent"}
    live = summaries["step49"]
    if stage == "dev":
        checks = {
            "complete_native_16": live["games"] == 16,
            "at_least_parity": live["candidate_score"] >= .5,
            "at_most_one_invalid": live["invalid_candidate_shots"] <= 1,
            "foul_rate_within_5_points": live["candidate_foul_rate"] <=
                                         live["opponent_foul_rate"] + .05,
        }
        return {"screen_passed": all(checks.values()), "checks": checks,
                "interpretation": "Small development screen only; no strength claim"}
    search = summaries["search8"]
    checks = {
        "complete_native_200": live["games"] == search["games"] == 100,
        "live_score_at_least_55pct": live["candidate_score"] >= .55,
        "live_paired_lower_95_above_parity":
            live["rack_bootstrap_95_interval"][0] > .5,
        "live_both_seats_at_least_parity":
            all(x >= .5 for x in live["seat_scores"].values()),
        "live_both_openings_at_least_parity":
            all(x >= .5 for x in live["opening_scores"].values()),
        "live_invalid_not_worse": live["invalid_candidate_shots"] <=
                                  live["invalid_opponent_shots"],
        "live_foul_rate_not_worse": live["candidate_foul_rate"] <=
                                    live["opponent_foul_rate"],
        "search8_score_at_least_60pct": search["candidate_score"] >= .6,
        "search8_paired_lower_95_above_parity":
            search["rack_bootstrap_95_interval"][0] > .5,
        "search8_both_seats_at_least_parity":
            all(x >= .5 for x in search["seat_scores"].values()),
        "search8_both_openings_at_least_parity":
            all(x >= .5 for x in search["opening_scores"].values()),
        "at_most_four_shot_limit_draws_each":
            live["shot_limit_draws"] <= 4 and search["shot_limit_draws"] <= 4,
    }
    return {"promotion_passed": all(checks.values()), "checks": checks,
            "interpretation": "Strong relative to playable step49 and local search8 only"}


def read_run(client, *, stage: str, bench_id: str, run_id: str,
             checkpoint_id: str, expected_runtime_hash: str,
             parent_deployment_id: str | None = None,
             workers: int = 4) -> dict:
    count = (len(spec_parent.identities(stage)) if parent_deployment_id else
             len(identities(stage)))
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.deployment_id is not None or selection is None or
            selection.split != "test" or
            selection.available_task_count != count or
            selection.selected_task_count != count or
            run.total_rollouts != count or run.options is None or
            any(getattr(run.options, key, None) != value
                for key, value in evaluation_options(stage).items())):
        raise RuntimeError("Run is not the completed pinned full-game evaluation")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != count or progress.terminal_rollouts != count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != count or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Full-game run has failed or unfinished native games")
    mapping, runtime_hash = _task_map(client, bench_id, stage,
                                       parent_deployment_id=parent_deployment_id)
    if runtime_hash != expected_runtime_hash:
        raise RuntimeError("Cloud runtime differs from pinned upload")
    rewards = _pages(client.evals.rewards.list_trajectory_rewards(
        run_id, limit=PAGE_SIZE), count)
    if ({item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != count):
        raise RuntimeError("Native rewards do not cover every task exactly once")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda item: audit_case(
            client, item, mapping[item.task_id], stage), rewards))
    if abs(_number(run.reward_mean) - sum(row["outcome"] for row in rows) / count) > 1e-5:
        raise RuntimeError("Native aggregate disagrees with replayed outcomes")
    opponents = sorted({row["opponent_kind"] for row in rows})
    summaries = {opponent: _pair_summary(rows, stage, opponent)
                 for opponent in opponents}
    return {"stage": stage, "run_id": run_id, "bench_id": bench_id,
            "checkpoint_id": checkpoint_id,
            "runtime_content_hash": runtime_hash,
            "native_env_done": count, "failed_rollouts": 0,
            "games": count, "opponents": summaries,
            **evaluate_gates(stage, summaries), "rows": rows}
