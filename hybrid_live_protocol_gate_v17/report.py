"""Local, fail-closed native audit and full-game checkpoint promotion gate.

This module does not submit an evaluation. A future launcher may pass completed
native run IDs to ``read_run`` after checking the live credit balance.
"""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

from hybrid_live_protocol_gate_v17.harness import (
    CANDIDATE_CHECKPOINT_ID, MAX_SHOTS, MAX_TOKENS, MODEL, PROJECT_ID, REWARD_NAME, VERSION,
    messages, play_game,
)
from hybrid_live_protocol_gate_v17.openings import game_identities, load_opening
from hybrid_live_protocol_gate_v17.spec import OPTIONS, SPEC_NAME, task_spec


def evaluation_options(stage: str) -> dict:
    """Keep shot inference identical; confirm may run more games concurrently."""
    if stage not in SPEC_NAME:
        raise ValueError("Unknown live-protocol match stage")
    options = dict(OPTIONS)
    if stage == "confirm":
        options["val_max_concurrent_trajectories"] = 32
    return options


BOOTSTRAP_SAMPLES = 10_000
PAGE_SIZE = 200


def _number(value: object, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"{label} must be a finite number")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    original = getattr(step, "messages", None)
    if not isinstance(original, list):
        raise RuntimeError("Native model step lacks a message transcript")
    result = []
    for item in original:
        role, content = getattr(item, "role", None), getattr(item, "content", None)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Native message is malformed")
        result.append({"role": role, "content": content})
    return result


def _collect_pages(first_page: object, *, expected: int, label: str) -> list[object]:
    rows: list[object] = []
    page = first_page
    cursors: set[str] = set()
    while True:
        items = page.items
        if len(items) > PAGE_SIZE or len(rows) + len(items) > expected:
            raise RuntimeError(f"{label}: too many rows")
        rows.extend(items)
        if not page.has_more:
            break
        cursor = page.next_cursor
        if not cursor or cursor in cursors or not items:
            raise RuntimeError(f"{label}: missing or repeated page cursor")
        cursors.add(cursor)
        page = page.get_next_page()
    if len(rows) != expected:
        raise RuntimeError(f"{label}: expected {expected} rows, got {len(rows)}")
    return rows


def _validate_row(row: dict, stage: str) -> None:
    kind, seed, seat = row["kind"], row["seed"], row["actor_seat"]
    opening = load_opening(stage, kind, seed)
    if (row.get("version") != VERSION or row.get("stage") != stage or
            row.get("candidate_prompt_mode") != "prompt-v14" or
            row.get("fixed_prompt_mode") != "league-v4" or
            row.get("output_token_cap") != MAX_TOKENS or
            row.get("opening_sha256") != opening["state_sha256"] or
            row.get("opening_geometry_sha256") != opening["geometry_sha256"] or
            row.get("termination_reason") != "ENV_DONE"):
        raise RuntimeError("Native game has changed identity, opening, or completion")
    outcome = _number(row.get("outcome"), "game outcome")
    shaped_reward = _number(row.get("reward"), "game reward")
    if outcome not in (0.0, 0.5, 1.0) or not 0.0 <= shaped_reward <= 1.0:
        raise RuntimeError("Native game has an invalid outcome")
    winner, ending = row.get("winner"), row.get("ending")
    if (winner not in (None, 0, 1) or
            outcome != (0.5 if winner is None else 1.0 if winner == seat else 0.0) or
            ending not in ("eight_ball", "shot_limit", "invalid_actor_shot", "invalid_opponent_shot") or
            (ending == "shot_limit") != (winner is None) or
            (ending == "invalid_actor_shot" and winner != 1 - seat) or
            (ending == "invalid_opponent_shot" and winner != seat) or
            (ending.startswith("invalid_") != bool(row.get("invalid_action")))):
        raise RuntimeError("Native game winner and ending disagree")
    shots = row.get("shots")
    if (type(shots) is not int or shots < 0 or shots > MAX_SHOTS or
            type(row.get("actor_shots")) is not int or
            type(row.get("opponent_shots")) is not int or
            row["actor_shots"] + row["opponent_shots"] != shots or
            any(type(row.get(key)) is not int or row[key] < 0 or row[key] > shots
                for key in ("actor_fouls", "opponent_fouls",
                            "actor_called_pots", "opponent_called_pots")) or
            row["actor_fouls"] > row["actor_shots"] or
            row["opponent_fouls"] > row["opponent_shots"] or
            row["actor_called_pots"] > row["actor_shots"] or
            row["opponent_called_pots"] > row["opponent_shots"]):
        raise RuntimeError("Native game shot counts are inconsistent")


def promotion_summary(rows: list[dict], *, stage: str = "confirm",
                      samples: int = BOOTSTRAP_SAMPLES) -> dict:
    """Promote only on a complete paired-rack direct match, never on partial wins."""
    if stage not in SPEC_NAME or samples < 1000:
        raise ValueError("Invalid promotion cohort or bootstrap count")
    expected = set(game_identities(stage))
    lookup = {(row["kind"], row["seed"], row["actor_seat"]): row for row in rows}
    if len(rows) != len(expected) or set(lookup) != expected:
        raise RuntimeError("Promotion report lacks every unique game in both seats")
    for row in rows:
        _validate_row(row, stage)
    racks = sorted({(kind, seed) for kind, seed, _seat in expected})
    paired_scores = [sum(lookup[kind, seed, seat]["outcome"] for seat in (0, 1)) / 2
                     for kind, seed in racks]
    rng = random.Random(20261126)
    draws = sorted(sum(rng.choices(paired_scores, k=len(racks))) / len(racks)
                   for _ in range(samples))
    interval = [round(draws[int(0.025 * samples)], 6),
                round(draws[int(0.975 * samples) - 1], 6)]
    seat_scores = {str(seat): sum(lookup[kind, seed, seat]["outcome"]
                                 for kind, seed in racks) / len(racks)
                   for seat in (0, 1)}
    cohort_scores = {kind: sum(lookup[kind, seed, seat]["outcome"]
                                    for cohort_kind, seed in racks if cohort_kind == kind
                                    for seat in (0, 1)) /
                             (2 * sum(cohort_kind == kind for cohort_kind, _ in racks))
                     for kind in ("post", "break")}
    invalid_actor = sum(row["ending"] == "invalid_actor_shot" for row in rows)
    invalid_fixed = sum(row["ending"] == "invalid_opponent_shot" for row in rows)
    candidate_shots = sum(row["actor_shots"] for row in rows)
    fixed_shots = sum(row["opponent_shots"] for row in rows)
    candidate_fouls = sum(row["actor_fouls"] for row in rows)
    fixed_fouls = sum(row["opponent_fouls"] for row in rows)
    if not candidate_shots or not fixed_shots:
        raise RuntimeError("Promotion match did not exercise both policies")
    candidate_foul_rate = candidate_fouls / candidate_shots
    fixed_foul_rate = fixed_fouls / fixed_shots
    shot_limit = sum(row["ending"] == "shot_limit" for row in rows)
    point = sum(paired_scores) / len(racks)
    return {
        "stage": stage, "racks": len(racks), "games": len(rows),
        "candidate_wins": sum(row["outcome"] == 1.0 for row in rows),
        "fixed_wins": sum(row["outcome"] == 0.0 for row in rows),
        "draws": sum(row["outcome"] == 0.5 for row in rows),
        "candidate_score": round(point, 6),
        "head_to_head_gain_over_parity": round(point - 0.5, 6),
        "rack_bootstrap_95_interval": interval,
        "seat_scores": {key: round(value, 6) for key, value in seat_scores.items()},
        "cohort_scores": {key: round(value, 6) for key, value in cohort_scores.items()},
        "invalid_actor_shots": invalid_actor,
        "invalid_fixed_shots": invalid_fixed,
        "candidate_shots": candidate_shots,
        "fixed_shots": fixed_shots,
        "candidate_fouls": candidate_fouls,
        "fixed_fouls": fixed_fouls,
        "candidate_foul_rate": round(candidate_foul_rate, 6),
        "fixed_foul_rate": round(fixed_foul_rate, 6),
        "shot_limit_draws": shot_limit,
        "predeclared_checkpoint_promotion_gate": {
            "criterion": ("confirmation candidate score >= 0.55 and rack-bootstrap "
                          "lower 95% score > 0.5; "
                          "each seat and opening cohort score >= 0.5; "
                          "candidate invalid shots <= fixed invalid shots; "
                          "candidate foul rate <= fixed foul rate; "
                          "at most 4 shot-limit draws"),
            "passed": (stage == "confirm" and point >= 0.55 and
                       interval[0] > 0.5 and
                       all(score >= 0.5 for score in seat_scores.values()) and
                       all(score >= 0.5 for score in cohort_scores.values()) and
                       invalid_actor <= invalid_fixed and
                       candidate_foul_rate <= fixed_foul_rate and
                       shot_limit <= 4),
        },
    }


def task_map(client, bench_id: str, stage: str) -> tuple[dict[str, tuple[str, int, int]], str]:
    spec = client.specs.retrieve(bench_id)
    if (spec.name != SPEC_NAME[stage] or
            client.specs.tasks.list(bench_id, split="train", limit=1).items):
        raise RuntimeError("Wrong promotion spec or unexpected training tasks")
    expected = set(game_identities(stage))
    expected_names = {task_spec(stage, *identity).name: identity for identity in expected}
    mapping = {}
    seen = set()
    runtimes = set()
    tasks = _collect_pages(client.specs.tasks.list(bench_id, split="test", limit=PAGE_SIZE),
                           expected=len(expected), label="promotion tasks")
    for item in tasks:
        identity = expected_names.get(item.label)
        if identity is None or identity in seen or not item.task_id or item.task_id in mapping:
            raise RuntimeError("Unexpected or duplicate promotion task")
        expected_task = task_spec(stage, *identity)
        if (item.run_command != expected_task.run_command or item.split != "test" or
                item.runtime_id is None or not item.env_vars or
                getattr(item.env_vars.get("POOL_MATCH_ORG_KEY"), "secret_ref", None) !=
                "POOL_MATCH_ORG_KEY"):
            raise RuntimeError("Promotion task altered its command, split, or secret")
        seen.add(identity)
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    if seen != expected or len(mapping) != len(expected) or len(runtimes) != 1:
        raise RuntimeError("Promotion spec lacks all games on one runtime")
    runtime = [item for item in client.specs.runtimes.list(bench_id)
               if item.runtime_id in runtimes]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("Promotion runtime lacks a cloud content hash")
    return mapping, runtime[0].content_hash


def audit_case(client, item: object, identity: tuple[str, int, int], stage: str) -> dict:
    kind, seed, seat = identity
    native_reward = _number(item.reward, "native reward")
    if native_reward not in (0.0, 0.5, 1.0):
        raise RuntimeError("Native reward is not a game outcome")
    actor = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                         include_reward_components=True)
    components = actor.reward_components or []
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            _number(actor.reward, "actor reward") != native_reward or
            actor.num_steps != len(actor.steps or []) or
            len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value, "reward component") != native_reward):
        raise RuntimeError("Actor native game is incomplete or changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native game explanation is malformed") from exc
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("stage"), saved.get("kind"), saved.get("seed"),
             saved.get("actor_seat")) != (stage, kind, seed, seat)):
        raise RuntimeError("Native game has the wrong fixture identity")
    fixed_id = saved.get("fixed_trajectory_id")
    if not isinstance(fixed_id, str) or fixed_id == item.trajectory_id:
        raise RuntimeError("Frozen opponent trajectory is missing")
    fixed = client.trajectories.retrieve(fixed_id, include_steps=True)
    if (fixed.status != "completed" or fixed.termination_reason != "ENV_DONE" or
            fixed.num_steps != len(fixed.steps or [])):
        raise RuntimeError("Frozen opponent trajectory is incomplete")
    actor_steps, fixed_steps = iter(actor.steps or []), iter(fixed.steps or [])
    actor_count = fixed_count = 0

    def replay_actor(_task: dict, prompt: str) -> str:
        nonlocal actor_count
        step = next(actor_steps)
        transcript = _messages(step)
        if len(transcript) != 3 or transcript[:2] != messages(prompt) or transcript[2]["role"] != "assistant":
            raise RuntimeError("Candidate native messages differ from v14")
        actor_count += 1
        return transcript[2]["content"]

    def replay_fixed(_task: dict, prompt: str) -> str:
        nonlocal fixed_count
        step = next(fixed_steps)
        transcript = _messages(step)
        if len(transcript) != 3 or transcript[:2] != messages(prompt) or transcript[2]["role"] != "assistant":
            raise RuntimeError("Fixed native messages differ from live league-v4")
        fixed_count += 1
        return transcript[2]["content"]

    try:
        result, replay = play_game(stage, kind, seed, seat, replay_actor, replay_fixed)
    except StopIteration as exc:
        raise RuntimeError("Native transcript ended before the replayed game") from exc
    if (result.termination_reason != "ENV_DONE" or result.outcome != native_reward or
            actor_count != actor.num_steps or fixed_count != fixed.num_steps or
            next(actor_steps, None) is not None or next(fixed_steps, None) is not None):
        raise RuntimeError("Native turns or winner differ from guarded replay")
    saved = dict(saved)
    saved.pop("fixed_trajectory_id")
    if saved != json.loads(json.dumps(replay)):
        raise RuntimeError("Native game differs from guarded replay")
    _validate_row(replay, stage)
    return replay | {"actor_trajectory_id": item.trajectory_id,
                     "fixed_trajectory_id": fixed_id}


def read_run(client, bench_id: str, run_id: str, *, stage: str,
             candidate_checkpoint_id: str, expected_runtime_hash: str,
             workers: int = 4) -> dict:
    """Audit every native turn before calculating a promotion decision."""
    if (stage not in SPEC_NAME or workers < 1 or
            candidate_checkpoint_id != CANDIDATE_CHECKPOINT_ID or
            not expected_runtime_hash):
        raise ValueError("Promotion audit requires pinned cohort, candidate, and runtime")
    game_count = len(game_identities(stage))
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != candidate_checkpoint_id or
            run.deployment_id is not None or selection is None or
            selection.split != "test" or
            selection.available_task_count != game_count or
            selection.selected_task_count != game_count or
            run.total_rollouts != game_count or run.options is None or
            any(getattr(run.options, name, None) != value
                for name, value in evaluation_options(stage).items())):
        raise RuntimeError("Run is not a complete pinned live-protocol match")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != game_count or
            progress.terminal_rollouts != game_count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != game_count or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Promotion match has missing or failed native games")
    mapping, runtime_hash = task_map(client, bench_id, stage)
    if runtime_hash != expected_runtime_hash:
        raise RuntimeError("Promotion runtime differs from the pinned upload")
    rewards = _collect_pages(
        client.evals.rewards.list_trajectory_rewards(run_id, limit=PAGE_SIZE),
        expected=game_count, label="promotion rewards")
    if ({item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != game_count):
        raise RuntimeError("Promotion match lacks one native reward per task")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda item: audit_case(client, item, mapping[item.task_id], stage),
                             rewards))
    if abs(_number(run.reward_mean, "run reward mean") -
           sum(row["outcome"] for row in rows) / game_count) > 1e-5:
        raise RuntimeError("Native aggregate differs from replayed outcomes")
    return {"run_id": run_id, "bench_id": bench_id,
            "candidate_checkpoint_id": candidate_checkpoint_id,
            "runtime_content_hash": runtime_hash,
            "native_env_done": len(rows), "failed_rollouts": 0,
            "rows": rows, "promotion": promotion_summary(rows, stage=stage)}
