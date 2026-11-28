"""Strict native transcript replay and paired-rack prompt A/B report."""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

from physics_v3.prompt import SYSTEM_PROMPT
from prompt_gate_v12.harness import REWARD_NAME, VERSION, play_game
from prompt_gate_v12.openings import game_identities, load_opening
from prompt_gate_v12.spec import GAME_COUNT, OPTIONS, SPEC_NAME, task_spec


PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
BOOTSTRAP_SAMPLES = 10_000
PAGE_SIZE = 200


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"{name} must be finite")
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
    """Reject truncated or duplicated SDK pages before auditing a full cohort."""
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


def task_map(client, bench_id: str) -> tuple[dict[str, tuple[str, int, int, str]], str]:
    spec = client.specs.retrieve(bench_id)
    if (spec.name != SPEC_NAME or
            client.specs.tasks.list(bench_id, split="train", limit=1).items):
        raise RuntimeError("Wrong prompt gate spec or unexpected training tasks")
    expected = set(game_identities())
    mapping = {}
    seen = set()
    runtimes = set()
    tasks = _collect_pages(
        client.specs.tasks.list(bench_id, split="test", limit=PAGE_SIZE),
        expected=GAME_COUNT, label="prompt gate tasks")
    for item in tasks:
        found = None
        for identity in expected:
            kind, seed, seat, variant = identity
            if item.label == task_spec(kind, seed, seat, variant).name:
                found = identity
                break
        if found is None or found in seen or not item.task_id or item.task_id in mapping:
            raise RuntimeError("Unexpected or duplicate prompt gate task")
        expected_task = task_spec(*found)
        if (item.run_command != expected_task.run_command or item.split != "test" or
                item.runtime_id is None or not item.env_vars or
                getattr(item.env_vars.get("POOL_MATCH_ORG_KEY"), "secret_ref", None) !=
                "POOL_MATCH_ORG_KEY"):
            raise RuntimeError("Prompt gate task altered its command, split, or secret")
        seen.add(found)
        mapping[item.task_id] = found
        runtimes.add(item.runtime_id)
    if seen != expected or len(mapping) != GAME_COUNT or len(runtimes) != 1:
        raise RuntimeError("Prompt gate lacks all 200 games on one runtime")
    runtime = [row for row in client.specs.runtimes.list(bench_id)
               if row.runtime_id in runtimes]
    if len(runtime) != 1 or not runtime[0].content_hash:
        raise RuntimeError("Prompt gate lacks one verifiable cloud runtime")
    return mapping, runtime[0].content_hash


def audit_case(client, item: object,
               identity: tuple[str, int, int, str]) -> dict:
    kind, seed, seat, variant = identity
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
        raise RuntimeError("Actor native game result is incomplete or changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native game explanation is malformed") from exc
    opening = load_opening(kind, seed)
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("kind"), saved.get("seed"), saved.get("actor_seat"),
             saved.get("variant")) != identity or
            saved.get("opening_sha256") != opening["state_sha256"] or
            saved.get("opening_geometry_sha256") != opening["geometry_sha256"]):
        raise RuntimeError("Native prompt game has wrong identity or opening")
    fixed_id = saved.get("fixed_trajectory_id")
    if not isinstance(fixed_id, str) or fixed_id == item.trajectory_id:
        raise RuntimeError("Frozen opponent trajectory is missing")
    fixed = client.trajectories.retrieve(fixed_id, include_steps=True)
    if (fixed.status != "completed" or fixed.termination_reason != "ENV_DONE" or
            fixed.num_steps != len(fixed.steps or [])):
        raise RuntimeError("Frozen opponent trajectory is incomplete")
    actor_steps, fixed_steps = iter(actor.steps or []), iter(fixed.steps or [])
    actor_count = fixed_count = 0

    def actor_reply(_task: dict, text: str) -> str:
        nonlocal actor_count
        step = next(actor_steps)
        messages = _messages(step)
        if (len(messages) != 3 or messages[:2] !=
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": text}] or
                messages[2]["role"] != "assistant"):
            raise RuntimeError("Actor native prompt differs from the selected arm")
        actor_count += 1
        return messages[2]["content"]

    def fixed_reply(_task: dict, text: str) -> str:
        nonlocal fixed_count
        step = next(fixed_steps)
        messages = _messages(step)
        if (len(messages) != 3 or messages[:2] !=
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": text}] or
                messages[2]["role"] != "assistant"):
            raise RuntimeError("Frozen opponent did not receive the v4 prompt")
        fixed_count += 1
        return messages[2]["content"]

    try:
        replay_result, replay = play_game(kind, seed, seat, variant,
                                          actor_reply, fixed_reply)
    except StopIteration as exc:
        raise RuntimeError("Native transcript ended before the replayed game") from exc
    if (replay_result.termination_reason != "ENV_DONE" or
            replay_result.outcome != native_reward or
            actor_count != actor.num_steps or fixed_count != fixed.num_steps or
            next(actor_steps, None) is not None or next(fixed_steps, None) is not None):
        raise RuntimeError("Native turns or winner differ from guarded replay")
    saved = dict(saved)
    saved.pop("fixed_trajectory_id")
    if saved != json.loads(json.dumps(replay)):
        raise RuntimeError("Native game timeline differs from guarded replay")
    return {"kind": kind, "seed": seed, "seat": seat, "variant": variant,
            "reward": native_reward, "winner": replay["winner"],
            "ending": replay["ending"], "shots": replay["shots"],
            "actor_fouls": replay["actor_fouls"],
            "actor_called_pots": replay["actor_called_pots"],
            "actor_trajectory_id": item.trajectory_id,
            "fixed_trajectory_id": fixed_id}


def paired_summary(rows: list[dict], *, samples: int = BOOTSTRAP_SAMPLES) -> dict:
    if samples < 1000:
        raise ValueError("Bootstrap needs at least 1000 draws")
    expected = set(game_identities())
    lookup = {(row["kind"], row["seed"], row["seat"], row["variant"]): row
              for row in rows}
    if len(rows) != GAME_COUNT or set(lookup) != expected:
        raise RuntimeError("Prompt comparison lacks all paired games")
    arms = {}
    for variant in ("v4", "v12"):
        arm = [row for row in rows if row["variant"] == variant]
        arms[variant] = {
            "games": len(arm), "wins": sum(row["reward"] == 1 for row in arm),
            "draws": sum(row["reward"] == 0.5 for row in arm),
            "invalid_actor_shots": sum(row["ending"] == "invalid_actor_shot" for row in arm),
            "actor_fouls": sum(row["actor_fouls"] for row in arm),
            "actor_called_pots": sum(row["actor_called_pots"] for row in arm),
        }
    racks = sorted({(kind, seed) for kind, seed, _seat, _variant in expected})
    rack_deltas = [sum(lookup[kind, seed, seat, "v12"]["reward"] -
                       lookup[kind, seed, seat, "v4"]["reward"]
                       for seat in (0, 1)) / 2 for kind, seed in racks]
    rng = random.Random(20261126)
    draws = sorted(sum(rng.choices(rack_deltas, k=len(racks))) / len(racks)
                   for _ in range(samples))
    interval = [round(draws[int(0.025 * samples)], 6),
                round(draws[int(0.975 * samples) - 1], 6)]
    point = round(sum(rack_deltas) / len(racks), 6)
    return {
        "arms": arms, "racks": len(racks),
        "v12_minus_v4_win_rate": point,
        "rack_bootstrap_95_interval": interval,
        "predeclared_prompt_switch_gate": {
            "criterion": "paired lower 95% bound > 0, no more invalid actor shots, no more actor fouls",
            "passed": (interval[0] > 0 and
                       arms["v12"]["invalid_actor_shots"] <=
                       arms["v4"]["invalid_actor_shots"] and
                       arms["v12"]["actor_fouls"] <= arms["v4"]["actor_fouls"]),
        },
    }


def read_run(client, bench_id: str, run_id: str, *, workers: int = 8) -> dict:
    if workers < 1:
        raise ValueError("workers must be positive")
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != CHECKPOINT_ID or
            run.deployment_id is not None or
            selection is None or selection.split != "test" or
            selection.available_task_count != GAME_COUNT or
            selection.selected_task_count != GAME_COUNT or
            run.total_rollouts != GAME_COUNT or
            run.options is None or any(getattr(run.options, name, None) != value
                                       for name, value in OPTIONS.items())):
        raise RuntimeError("Run is not a complete same-checkpoint prompt A/B")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != GAME_COUNT or
            progress.terminal_rollouts != GAME_COUNT or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != GAME_COUNT or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Prompt A/B has missing or failed native games")
    mapping, runtime_hash = task_map(client, bench_id)
    rewards = _collect_pages(
        client.evals.rewards.list_trajectory_rewards(run_id, limit=PAGE_SIZE),
        expected=GAME_COUNT, label="prompt gate native rewards")
    if (len(rewards) != GAME_COUNT or
            {item.task_id for item in rewards} != set(mapping) or
            len({item.trajectory_id for item in rewards}) != GAME_COUNT):
        raise RuntimeError("Prompt A/B lacks one unique native reward per task")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda item: audit_case(client, item, mapping[item.task_id]),
                             rewards))
    expected_mean = sum(row["reward"] for row in rows) / GAME_COUNT
    if abs(_number(run.reward_mean, "run reward mean") - expected_mean) > 1e-5:
        raise RuntimeError("Native aggregate differs from replayed outcomes")
    return {"run_id": run_id, "bench_id": bench_id,
            "runtime_content_hash": runtime_hash,
            "native_env_done": len(rows), "failed_rollouts": 0,
            "rows": rows, "comparison": paired_summary(rows)}
