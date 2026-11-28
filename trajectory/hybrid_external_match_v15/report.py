"""Native transcript and guarded physical replay for the external matches."""

from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from hybrid_checkpoint_gate_v14.report import _collect_pages, _messages, _number
from hybrid_external_match_v15.harness import (
    CHECKPOINT_ENV, DEPLOYMENT_ENV, MODEL, PROJECT_ID, REWARD_NAME, VERSION,
    messages, play_game,
)
from hybrid_external_match_v15.openings import identities, load_opening
from hybrid_external_match_v15.spec import MODELS, OPTIONS, build_spec


GAME_COUNT = len(identities())


def task_map(client, bench_id: str, arm: str, deployment_id: str,
             checkpoint_id: str) -> tuple[dict[str, tuple[str, int, int]], str]:
    local = build_spec(arm, deployment_id, checkpoint_id)
    spec = client.specs.retrieve(bench_id)
    if (spec.agent_id != PROJECT_ID or spec.name != local.name or
            spec.description != local.description or
            not client.specs.retrieve_readiness(bench_id).ready or
            client.specs.tasks.list(bench_id, split="train", limit=1).items):
        raise RuntimeError("External match spec identity or readiness changed")
    expected = {task.name: (kind, seed, seat)
                for task, (kind, seed, seat) in zip(local.tasks, identities())}
    mapping, runtimes = {}, set()
    tasks = _collect_pages(client.specs.tasks.list(bench_id, split="test", limit=100),
                           expected=GAME_COUNT, label="external match tasks")
    for item in tasks:
        identity = expected.get(item.label)
        if identity is None or item.task_id in mapping or not item.task_id:
            raise RuntimeError("External match task duplicated or changed")
        target = next(task for task in local.tasks if task.name == item.label)
        if (item.run_command != target.run_command or item.split != "test" or
                not item.runtime_id or item.build_status != "ready" or
                not item.env_vars or
                getattr(item.env_vars.get("POOL_MATCH_ORG_KEY"), "secret_ref", None) !=
                "POOL_MATCH_ORG_KEY" or
                item.env_vars.get(DEPLOYMENT_ENV) != deployment_id or
                item.env_vars.get(CHECKPOINT_ENV) != checkpoint_id or
                {tag.label for tag in item.task_categories or []} != set(target.tags)):
            raise RuntimeError("External match task command, secret, or bot changed")
        mapping[item.task_id] = identity
        runtimes.add(item.runtime_id)
    if len(mapping) != GAME_COUNT or set(mapping.values()) != set(identities()) or \
            len(runtimes) != 1:
        raise RuntimeError("External match lacks all paired games on one runtime")
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id in runtimes]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("External match cloud runtime is unverified")
    return mapping, runtime[0].content_hash


def audit_case(client, item, identity: tuple[str, int, int],
               deployment_id: str, checkpoint_id: str) -> dict:
    kind, seed, seat = identity
    outcome = _number(item.reward, "native outcome")
    if outcome not in (0.0, 0.5, 1.0):
        raise RuntimeError("Native external reward is not a game result")
    actor = client.trajectories.retrieve(item.trajectory_id, include_steps=True,
                                         include_reward_components=True)
    components = actor.reward_components or []
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            _number(actor.reward, "actor outcome") != outcome or
            actor.num_steps != len(actor.steps or []) or
            len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value, "native component") != outcome):
        raise RuntimeError("Native actor game or reward component changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native external result is malformed") from exc
    opening = load_opening(kind, seed)
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("kind"), saved.get("seed"), saved.get("actor_seat")) != identity or
            saved.get("opening_sha256") != opening["state_sha256"] or
            saved.get("opening_geometry_sha256") != opening["geometry_sha256"] or
            saved.get("fixed_deployment_id") != deployment_id or
            saved.get("fixed_checkpoint_id") != checkpoint_id):
        raise RuntimeError("Native external game has another opening or bot")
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
        if len(transcript) != 3 or transcript[:2] != messages(prompt) or \
                transcript[2]["role"] != "assistant":
            raise RuntimeError("External actor messages differ from prompt v14")
        actor_count += 1
        return transcript[2]["content"]

    def replay_fixed(_task: dict, prompt: str) -> str:
        nonlocal fixed_count
        transcript = _messages(next(fixed_steps))
        if len(transcript) != 3 or transcript[:2] != messages(prompt) or \
                transcript[2]["role"] != "assistant":
            raise RuntimeError("Fixed Qwen messages differ from prompt v14")
        fixed_count += 1
        return transcript[2]["content"]

    try:
        result, replay = play_game(kind, seed, seat, replay_actor, replay_fixed)
    except StopIteration as exc:
        raise RuntimeError("Native turns ended before physical replay") from exc
    if (result.termination_reason != "ENV_DONE" or result.outcome != outcome or
            actor_count != actor.num_steps or fixed_count != fixed.num_steps or
            next(actor_steps, None) is not None or
            next(fixed_steps, None) is not None):
        raise RuntimeError("Native winner or turns differ from physical replay")
    expected = dict(saved)
    for key in ("fixed_trajectory_id", "fixed_deployment_id", "fixed_checkpoint_id"):
        expected.pop(key)
    if expected != json.loads(json.dumps(replay)):
        raise RuntimeError("Native external result differs from guarded replay")
    return replay | {"actor_trajectory_id": item.trajectory_id,
                     "fixed_trajectory_id": fixed_id}


def read_run(client, bench_id: str, run_id: str, *, arm: str, model: str,
             deployment_id: str, checkpoint_id: str,
             expected_runtime_hash: str) -> dict:
    if model not in MODELS or not expected_runtime_hash:
        raise ValueError("External match needs a model and pinned cloud runtime")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODELS[model] or
            run.parent_checkpoint_id is not None or
            run.training_run_id is not None or run.deployment_id is not None or
            run.total_rollouts != GAME_COUNT or selection is None or
            selection.split != "test" or
            selection.available_task_count != GAME_COUNT or
            selection.selected_task_count != GAME_COUNT or
            run.options is None or
            any(getattr(run.options, key, None) != value
                for key, value in OPTIONS.items())):
        raise RuntimeError("External evaluation changed model, cases, or options")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or
            progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != GAME_COUNT or
            any(getattr(live, key, None) != 0 for key in
                ("failed_rollouts", "cancelled_rollouts", "running_rollouts",
                 "waiting_rollouts", "awaiting_result_rollouts"))):
        raise RuntimeError("External evaluation has failed or unfinished games")
    mapping, cloud_hash = task_map(client, bench_id, arm, deployment_id,
                                   checkpoint_id)
    if cloud_hash != expected_runtime_hash:
        raise RuntimeError("External match runtime changed after upload")
    rewards = _collect_pages(
        client.evals.rewards.list_trajectory_rewards(run_id, limit=100),
        expected=GAME_COUNT, label="external game rewards")
    if (set(item.task_id for item in rewards) != set(mapping) or
            len({item.trajectory_id for item in rewards}) != GAME_COUNT):
        raise RuntimeError("External match lacks one unique reward per game")
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(
            lambda item: audit_case(client, item, mapping[item.task_id],
                                    deployment_id, checkpoint_id), rewards))
    if run.reward_mean is None or abs(float(run.reward_mean) -
                                      sum(row["outcome"] for row in rows) /
                                      GAME_COUNT) > 1e-5:
        raise RuntimeError("External match mean differs from native games")
    actor_score = sum(row["outcome"] for row in rows) / GAME_COUNT
    return {"arm": arm, "model": MODELS[model], "eval_id": run_id,
            "bench_id": bench_id, "checkpoint_id": checkpoint_id,
            "deployment_id": deployment_id, "runtime_content_hash": cloud_hash,
            "native_env_done": GAME_COUNT, "failed_rollouts": 0,
            "actor_score": round(actor_score, 6),
            "qwen_score": round(1 - actor_score, 6),
            "actor_wins": sum(row["outcome"] == 1 for row in rows),
            "qwen_wins": sum(row["outcome"] == 0 for row in rows),
            "draws": sum(row["outcome"] == .5 for row in rows),
            "seat_scores": {str(seat): round(
                sum(row["outcome"] for row in rows if row["actor_seat"] == seat) / 12,
                6) for seat in (0, 1)},
            "cohort_scores": {kind: round(
                sum(row["outcome"] for row in rows if row["kind"] == kind) / 12,
                6) for kind in ("post", "break")},
            "endings": dict(Counter(row["ending"] for row in rows)),
            "rows": sorted(rows, key=lambda row: (row["kind"], row["seed"],
                                                   row["actor_seat"]))}


def compare_arms(step49: dict, candidate: dict, *, samples: int = 10_000) -> dict:
    """Qwen gain on identical model, rack, seat, prompt, and physical runtime."""
    if samples < 1000 or step49.get("arm") != "step49" or \
            candidate.get("arm") != "candidate" or \
            step49.get("checkpoint_id") == candidate.get("checkpoint_id") or \
            step49["model"] != candidate["model"] or \
            step49["runtime_content_hash"] != candidate["runtime_content_hash"]:
        raise ValueError("External arms need distinct Qwen weights, same model and runtime")
    def lookup(report: dict) -> dict:
        rows = report["rows"]
        mapping = {(row["kind"], row["seed"], row["actor_seat"]): row
                   for row in rows}
        if len(rows) != GAME_COUNT or set(mapping) != set(identities()):
            raise RuntimeError("External comparison lacks paired cases")
        return mapping
    base, new = lookup(step49), lookup(candidate)
    racks = [(kind, seed) for kind in ("post", "break")
             for seed in sorted({s for k, s, _ in identities() if k == kind})]
    deltas = [sum(base[kind, seed, seat]["outcome"] -
                  new[kind, seed, seat]["outcome"] for seat in (0, 1)) / 2
              for kind, seed in racks]
    rng = random.Random(20261127)
    draws = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas)
                   for _ in range(samples))
    return {"model": candidate["model"], "racks": len(racks),
            "games_per_arm": GAME_COUNT,
            "step49_qwen_score": step49["qwen_score"],
            "candidate_qwen_score": candidate["qwen_score"],
            "candidate_minus_step49_qwen_score": round(sum(deltas) / len(deltas), 6),
            "paired_rack_bootstrap_95_interval":
                [round(draws[int(.025 * samples)], 6),
                 round(draws[int(.975 * samples) - 1], 6)],
            "wins_by_rack": sum(delta > 0 for delta in deltas),
            "losses_by_rack": sum(delta < 0 for delta in deltas),
            "ties_by_rack": sum(delta == 0 for delta in deltas)}
