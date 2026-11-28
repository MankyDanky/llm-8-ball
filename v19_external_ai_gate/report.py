"""Strict native transcript and guarded physical replay for external matches."""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

from v19_external_ai_gate.harness import (
    CHECKPOINT_ENV, DEPLOYMENT_ENV, MAX_SHOTS, MAX_TOKENS, MODEL, PROJECT_ID,
    REWARD_NAME, SECRET_NAME, VERSION, messages, play_game,
)
from v19_external_ai_gate.openings import game_identities, load_opening
from v19_external_ai_gate.spec import MODELS, OPTIONS, build_spec


PAGE_SIZE = 100


def _number(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError("Expected finite native reward")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    source = getattr(step, "messages", None)
    if not isinstance(source, list):
        raise RuntimeError("Native model step lacks messages")
    result = []
    for item in source:
        role, content = getattr(item, "role", None), getattr(item, "content", None)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Native model message is malformed")
        result.append({"role": role, "content": content})
    return result


def _pages(page: object, expected: int) -> list[object]:
    result = []
    cursors = set()
    while True:
        rows = page.items
        if len(rows) > PAGE_SIZE or len(result) + len(rows) > expected:
            raise RuntimeError("Too many native rows")
        result.extend(rows)
        if not page.has_more:
            break
        cursor = page.next_cursor
        if not cursor or cursor in cursors or not rows:
            raise RuntimeError("Missing or repeated native page cursor")
        cursors.add(cursor)
        page = page.get_next_page()
    if len(result) != expected:
        raise RuntimeError(f"Expected {expected} native rows, got {len(result)}")
    return result


def task_map(client, bench_id: str, stage: str, deployment_id: str,
             checkpoint_id: str) -> tuple[dict[str, tuple[int, int]], str]:
    local = build_spec(stage, deployment_id, checkpoint_id)
    spec = client.specs.retrieve(bench_id)
    if (spec.agent_id != PROJECT_ID or spec.name != local.name or
            spec.description != local.description or
            not client.specs.retrieve_readiness(bench_id).ready or
            client.specs.tasks.list(bench_id, split="train", limit=1).items):
        raise RuntimeError("External spec identity or readiness changed")
    expected = {task.name: identity
                for task, identity in zip(local.tasks, game_identities(stage))}
    targets = {task.name: task for task in local.tasks}
    mapping = {}
    runtimes = set()
    tasks = _pages(client.specs.tasks.list(
        bench_id, split="test", limit=PAGE_SIZE), len(expected))
    for item in tasks:
        identity = expected.get(item.label)
        if identity is None or not item.task_id or item.task_id in mapping:
            raise RuntimeError("External task duplicated or changed")
        target = targets[item.label]
        environment = item.env_vars or {}
        if (item.run_command != target.run_command or item.split != "test" or
                not item.runtime_id or item.build_status != "ready" or
                getattr(environment.get(SECRET_NAME), "secret_ref", None) != SECRET_NAME or
                environment.get(DEPLOYMENT_ENV) != deployment_id or
                environment.get(CHECKPOINT_ENV) != checkpoint_id or
                {tag.label for tag in item.task_categories or []} != set(target.tags)):
            raise RuntimeError("External task command, secret, or bot changed")
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    if len(mapping) != len(expected) or set(mapping.values()) != set(expected.values()) or \
            len(runtimes) != 1:
        raise RuntimeError("External spec lacks paired games on one runtime")
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id in runtimes]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("External runtime has no cloud content hash")
    return mapping, runtime[0].content_hash


def audit_case(client, item: object, identity: tuple[int, int], stage: str,
               deployment_id: str, checkpoint_id: str) -> dict:
    seed, seat = identity
    native_reward = _number(item.reward)
    if native_reward not in (0.0, 0.5, 1.0):
        raise RuntimeError("Native external reward is not a game outcome")
    actor = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                         include_reward_components=True)
    components = actor.reward_components or []
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            _number(actor.reward) != native_reward or
            actor.num_steps != len(actor.steps or []) or
            len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value) != native_reward):
        raise RuntimeError("Native external actor game or reward changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native external result is malformed") from exc
    opening = load_opening(stage, seed)
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("stage"), saved.get("kind"), saved.get("seed"),
             saved.get("actor_seat")) != (stage, "break", seed, seat) or
            saved.get("opening_sha256") != opening["state_sha256"] or
            saved.get("opening_geometry_sha256") != opening["geometry_sha256"] or
            saved.get("rack_parameters") != opening["rack_parameters"] or
            saved.get("fixed_deployment_id") != deployment_id or
            saved.get("fixed_checkpoint_id") != checkpoint_id or
            saved.get("prompt_mode") != "prompt-v14" or
            saved.get("output_token_cap") != MAX_TOKENS):
        raise RuntimeError("Native external game changed its rack or bot")
    fixed_id = saved.get("fixed_trajectory_id")
    if not isinstance(fixed_id, str) or fixed_id == item.trajectory_id:
        raise RuntimeError("Fixed Qwen trajectory is missing")
    fixed = client.trajectories.retrieve(fixed_id, include_steps=True)
    if (fixed.status != "completed" or fixed.termination_reason != "ENV_DONE" or
            fixed.num_steps != len(fixed.steps or [])):
        raise RuntimeError("Fixed Qwen native turns are incomplete")
    actor_steps, fixed_steps = iter(actor.steps or []), iter(fixed.steps or [])
    actor_count = fixed_count = 0

    def replay_actor(_task: dict, prompt: str) -> str:
        nonlocal actor_count
        transcript = _messages(next(actor_steps))
        if (len(transcript) != 3 or transcript[:2] != messages(prompt) or
                transcript[2]["role"] != "assistant"):
            raise RuntimeError("External messages differ from prompt-v14")
        actor_count += 1
        return transcript[2]["content"]

    def replay_fixed(_task: dict, prompt: str) -> str:
        nonlocal fixed_count
        transcript = _messages(next(fixed_steps))
        if (len(transcript) != 3 or transcript[:2] != messages(prompt) or
                transcript[2]["role"] != "assistant"):
            raise RuntimeError("Fixed Qwen messages differ from prompt-v14")
        fixed_count += 1
        return transcript[2]["content"]

    try:
        result, replay = play_game(stage, seed, seat, replay_actor, replay_fixed)
    except StopIteration as exc:
        raise RuntimeError("Native turns ended before physical replay") from exc
    if (result.termination_reason != "ENV_DONE" or result.outcome != native_reward or
            actor_count != actor.num_steps or fixed_count != fixed.num_steps or
            next(actor_steps, None) is not None or next(fixed_steps, None) is not None):
        raise RuntimeError("Native winner or turns differ from guarded replay")
    expected = dict(saved)
    for key in ("fixed_trajectory_id", "fixed_deployment_id", "fixed_checkpoint_id"):
        expected.pop(key)
    if expected != json.loads(json.dumps(replay)):
        raise RuntimeError("Native game differs from guarded physical replay")
    return replay | {"actor_trajectory_id": item.trajectory_id,
                     "fixed_trajectory_id": fixed_id}


def _summarize(rows: list[dict], stage: str) -> dict:
    expected = set(game_identities(stage))
    lookup = {(row["seed"], row["actor_seat"]): row for row in rows}
    if len(rows) != len(expected) or set(lookup) != expected:
        raise RuntimeError("External report lacks every paired game")
    seeds = sorted({seed for seed, _seat in expected})
    qwen_pair_scores = [sum(1 - lookup[seed, seat]["outcome"]
                            for seat in (0, 1)) / 2 for seed in seeds]
    qwen_score = sum(qwen_pair_scores) / len(seeds)
    rng = random.Random(20261126)
    draws = sorted(sum(rng.choices(qwen_pair_scores, k=len(seeds))) / len(seeds)
                   for _ in range(10_000))
    qwen_shots = sum(row["opponent_shots"] for row in rows)
    external_shots = sum(row["actor_shots"] for row in rows)
    if not qwen_shots or not external_shots:
        raise RuntimeError("Both policies must play actual shots")
    return {"games": len(rows), "racks": len(seeds),
            "qwen_score": round(qwen_score, 6),
            "external_score": round(1 - qwen_score, 6),
            "qwen_paired_rack_bootstrap_95_interval":
                [round(draws[250], 6), round(draws[9749], 6)],
            "qwen_wins": sum(row["outcome"] == 0 for row in rows),
            "external_wins": sum(row["outcome"] == 1 for row in rows),
            "draws": sum(row["outcome"] == .5 for row in rows),
            "qwen_score_by_seat": {str(seat): round(
                sum(1 - lookup[seed, 1-seat]["outcome"] for seed in seeds) /
                len(seeds), 6) for seat in (0, 1)},
            "qwen_shots": qwen_shots, "external_shots": external_shots,
            "qwen_fouls": sum(row["opponent_fouls"] for row in rows),
            "external_fouls": sum(row["actor_fouls"] for row in rows),
            "qwen_foul_rate": round(sum(row["opponent_fouls"] for row in rows) /
                                    qwen_shots, 6),
            "external_foul_rate": round(sum(row["actor_fouls"] for row in rows) /
                                        external_shots, 6),
            "qwen_invalid_shots": sum(row["ending"] == "invalid_opponent_shot"
                                      for row in rows),
            "external_invalid_shots": sum(row["ending"] == "invalid_actor_shot"
                                          for row in rows),
            "shot_limit_draws": sum(row["ending"] == "shot_limit" for row in rows)}


def read_run(client, bench_id: str, run_id: str, *, stage: str, model: str,
             deployment_id: str, checkpoint_id: str,
             expected_runtime_hash: str) -> dict:
    if stage not in ("dev", "confirm") or model not in MODELS or not expected_runtime_hash:
        raise ValueError("External report requires pinned stage, model, and runtime")
    count = len(game_identities(stage))
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODELS[model] or
            run.parent_checkpoint_id is not None or
            run.training_run_id is not None or run.deployment_id is not None or
            run.total_rollouts != count or selection is None or
            selection.split != "test" or
            selection.available_task_count != count or
            selection.selected_task_count != count or run.options is None or
            any(getattr(run.options, key, None) != value
                for key, value in OPTIONS.items())):
        raise RuntimeError("External run changed model, cases, or options")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != count or progress.terminal_rollouts != count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != count or
            any(getattr(live, key, None) != 0 for key in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("External run has failed or unfinished native games")
    mapping, cloud_hash = task_map(client, bench_id, stage, deployment_id,
                                   checkpoint_id)
    if cloud_hash != expected_runtime_hash:
        raise RuntimeError("External runtime changed after upload")
    rewards = _pages(client.evals.rewards.list_trajectory_rewards(
        run_id, limit=PAGE_SIZE), count)
    if ({item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != count):
        raise RuntimeError("External run lacks one reward per game")
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(
            lambda item: audit_case(client, item, mapping[item.task_id], stage,
                                    deployment_id, checkpoint_id), rewards))
    if run.reward_mean is None or abs(float(run.reward_mean) -
                                      sum(row["outcome"] for row in rows) / count) > 1e-5:
        raise RuntimeError("External aggregate differs from native games")
    summary = _summarize(rows, stage)
    return {"stage": stage, "model": MODELS[model], "eval_id": run_id,
            "bench_id": bench_id, "checkpoint_id": checkpoint_id,
            "deployment_id": deployment_id,
            "runtime_content_hash": cloud_hash,
            "native_env_done": count, "failed_rollouts": 0,
            **summary,
            "validity_gate_passed": True,
            "rows": sorted(rows, key=lambda row: (row["seed"], row["actor_seat"]))}
