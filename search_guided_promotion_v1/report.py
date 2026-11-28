"""Strict native transcript/physics replay and paired-rack promotion decision."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from trajectory import Client

from decision_v11.constants import SECRET_NAME
from physics_v3.prompt import SYSTEM_PROMPT
from search_guided_promotion_v1.harness import (MAX_SHOTS, REWARD_NAME, VERSION,
                                                play_game)
from search_guided_promotion_v1.openings import (KINDS, game_identities,
                                                 identities, load_opening)
from search_guided_promotion_v1.spec import GAME_COUNTS, INFERENCE, SPEC_NAMES, task_spec


ORG = "sf-hackathon"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
MODEL = "Qwen/Qwen3.6-35B-A3B"
BASELINE_CHECKPOINT_ID = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
BASELINE_TRAINING_ID = "trn_6ccf4637e4cf4695a86fa98d10de3278"
TASK_LABEL = re.compile(
    r"sgp-v1-(dev|confirm)-(post|break)-(\d{10})-vs-(step49|search24)-seat-([01])")
BOOTSTRAP_SAMPLES = 20_000


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"{name} is not finite")
    return float(value)


def _messages(step: object) -> list[dict[str, str]]:
    messages = getattr(step, "messages", None)
    if not isinstance(messages, list):
        raise RuntimeError("Native model step lacks a transcript")
    result = []
    for message in messages:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise RuntimeError("Native model message is malformed")
        result.append({"role": role, "content": content})
    return result


def audit_case(item: object, actor: object, fixed: object | None, *,
               stage: str, kind: str, seed: int, opponent: str,
               seat: int) -> dict:
    """Recreate every prompt, v3 action, guarded event, and terminal winner."""
    native_reward = _number(getattr(item, "reward", None), "native reward")
    if native_reward not in (0.0, 1.0):
        raise RuntimeError("A full-game gate needs a winner, not a draw")
    if (actor.status != "completed" or actor.termination_reason != "ENV_DONE" or
            actor.task_id not in (None, item.task_id) or
            _number(actor.reward, "actor reward") != native_reward or
            actor.num_steps != len(actor.steps or [])):
        raise RuntimeError("Actor trajectory is not a clean native game")
    components = actor.reward_components or []
    if (len(components) != 1 or components[0].name != REWARD_NAME or
            _number(components[0].value, "reward component") != native_reward or
            _number(components[0].weight, "reward weight") != 1.0):
        raise RuntimeError("Native game component is missing or changed")
    try:
        saved = json.loads(components[0].explanation)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Native game explanation is malformed") from exc
    opening = load_opening(stage, kind, seed)
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or
            (saved.get("stage"), saved.get("kind"), saved.get("seed"),
             saved.get("opponent"), saved.get("actor_seat")) !=
            (stage, kind, seed, opponent, seat) or
            saved.get("opening") != opening["opening"] or
            saved.get("opening_sha256") != opening["state_sha256"] or
            saved.get("geometry_sha256") != opening["geometry_sha256"] or
            saved.get("actor_trajectory_id") != item.trajectory_id):
        raise RuntimeError("Native game has wrong actor, opponent, or opening")
    if opponent == "step49":
        if (fixed is None or not saved.get("fixed_trajectory_id") or
                saved["fixed_trajectory_id"] == item.trajectory_id or
                fixed.status != "completed" or
                fixed.termination_reason != "ENV_DONE" or
                fixed.num_steps != len(fixed.steps or [])):
            raise RuntimeError("Frozen step49 trajectory is missing or incomplete")
    elif fixed is not None or saved.get("fixed_trajectory_id") is not None:
        raise RuntimeError("Private search task claims a frozen model trajectory")
    actor_steps = iter(actor.steps or [])
    fixed_steps = iter(fixed.steps or []) if fixed is not None else None
    actor_calls = fixed_calls = 0

    def actor_reply(expected: list[dict[str, str]]) -> tuple[str, None]:
        nonlocal actor_calls
        step = next(actor_steps)
        messages = _messages(step)
        if len(messages) != 3 or messages[:2] != expected or \
                messages[2]["role"] != "assistant":
            raise RuntimeError("Actor saw a prompt unlike playable league-v4")
        actor_calls += 1
        return messages[2]["content"], None

    def fixed_reply(task: dict, text: str) -> str:
        nonlocal fixed_calls
        del task
        assert fixed_steps is not None
        step = next(fixed_steps)
        messages = _messages(step)
        expected = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text}]
        if len(messages) != 3 or messages[:2] != expected or \
                messages[2]["role"] != "assistant":
            raise RuntimeError("Frozen step49 saw a different playable prompt")
        fixed_calls += 1
        return messages[2]["content"]

    try:
        replay_reward, replay = play_game(
            stage, kind, seed, opponent, seat, actor_reply,
            fixed_reply if fixed_steps is not None else None)
    except StopIteration as exc:
        raise RuntimeError("Native transcript ended before a game winner") from exc
    if (replay_reward != native_reward or actor_calls != actor.num_steps or
            replay["actor_calls"] != actor_calls or
            replay["fixed_calls"] != fixed_calls or
            (fixed is not None and fixed_calls != fixed.num_steps)):
        raise RuntimeError("Native turns, winner, or reward differs from guarded replay")
    for name in ("actor_prompt_tokens_reported", "actor_completion_tokens_reported"):
        value = saved.pop(name, None)
        if type(value) is not int or value < 0:
            raise RuntimeError(f"Native {name} is malformed")
        replay.pop(name)
    saved.pop("actor_trajectory_id")
    fixed_id = saved.pop("fixed_trajectory_id")
    usage = {"calls": 0, "usage_reported_calls": 0,
             "prompt_tokens_when_reported": 0,
             "completion_tokens_when_reported": 0}
    if opponent == "step49":
        usage = saved.pop("fixed_usage", None)
        if (not isinstance(usage, dict) or usage.get("calls") != fixed_calls or
                type(usage.get("usage_reported_calls")) is not int or
                not 0 <= usage["usage_reported_calls"] <= fixed_calls or
                any(type(usage.get(key)) not in (int, float) or usage[key] < 0
                    for key in ("elapsed_seconds", "prompt_tokens_when_reported",
                                "completion_tokens_when_reported"))):
            raise RuntimeError("Frozen step49 usage disagrees with native calls")
    if saved != json.loads(json.dumps(replay)):
        raise RuntimeError("Native game timeline differs from guarded replay")
    if (replay["shots"] > MAX_SHOTS or
            replay["attempts"] not in (replay["shots"], replay["shots"] + 1) or
            replay["attempts"] != actor_calls + fixed_calls + replay["search_calls"] or
            replay["groups"] not in (["open", "open"], ["solids", "stripes"],
                                     ["stripes", "solids"])):
        raise RuntimeError("Native move counts or group assignments are impossible")
    if replay["ending"] == "eight_ball":
        terminal = replay["terminal_shot"]
        if (not isinstance(terminal, dict) or "8" not in terminal["pocketed"] or
                replay["winner"] != (1 - terminal["player"] if terminal["foul"]
                                     else terminal["player"])):
            raise RuntimeError("Terminal 8-ball winner contradicts guarded physics")
    elif replay["ending"] not in ("invalid_actor_shot", "invalid_fixed_shot"):
        raise RuntimeError("Game has no terminal 8-ball or invalid-shot forfeit")
    return {"stage": stage, "kind": kind, "seed": seed, "opponent": opponent,
            "seat": seat, "reward": native_reward, "ending": replay["ending"],
            "winner": replay["winner"], "shots": replay["shots"],
            "actor_calls": actor_calls, "opponent_calls": fixed_calls + replay["search_calls"],
            "actor_fouls": replay["actor_fouls"],
            "opponent_fouls": replay["opponent_fouls"],
            "actor_trajectory_id": item.trajectory_id,
            "fixed_trajectory_id": fixed_id,
            "fixed_usage": usage}


def _interval(values: list[float], seed: int,
              samples: int = BOOTSTRAP_SAMPLES) -> list[float]:
    if not values or samples < 1000:
        raise ValueError("Paired rack bootstrap needs nonempty data and 1000 samples")
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                   for _ in range(samples))
    return [round(draws[int(0.025 * samples)], 6),
            round(draws[int(0.975 * samples) - 1], 6)]


def summarize_pair(stage: str, baseline: list[dict],
                   candidate: list[dict], *, samples: int = BOOTSTRAP_SAMPLES) -> dict:
    """Predeclared sealed test: paired rack gain and direct step49 win rate."""
    expected = set(game_identities(stage))

    def index(rows: list[dict]) -> dict[tuple[str, int, str, int], dict]:
        result = {}
        for row in rows:
            key = (row.get("kind"), row.get("seed"),
                   row.get("opponent"), row.get("seat"))
            if (row.get("stage") != stage or key not in expected or key in result or
                    row.get("reward") not in (0.0, 1.0)):
                raise RuntimeError("Wrong, missing, or duplicated native game identity")
            result[key] = row
        if set(result) != expected:
            raise RuntimeError("Both opponent arms and seats must be complete")
        return result

    base, cand = index(baseline), index(candidate)
    arms = {}
    for opponent in ("step49", "search24"):
        racks = identities(stage)
        differences = [mean(cand[kind, seed, opponent, seat]["reward"] -
                            base[kind, seed, opponent, seat]["reward"]
                            for seat in (0, 1)) for kind, seed in racks]
        base_rows = [base[kind, seed, opponent, seat] for kind, seed in racks
                     for seat in (0, 1)]
        cand_rows = [cand[kind, seed, opponent, seat] for kind, seed in racks
                     for seat in (0, 1)]
        invalid_base = sum(row["ending"] == "invalid_actor_shot" for row in base_rows)
        invalid_cand = sum(row["ending"] == "invalid_actor_shot" for row in cand_rows)
        arms[opponent] = {
            "racks": len(racks), "games_per_checkpoint": len(base_rows),
            "baseline_win_rate": round(mean(row["reward"] for row in base_rows), 6),
            "candidate_win_rate": round(mean(row["reward"] for row in cand_rows), 6),
            "candidate_minus_baseline": round(mean(differences), 6),
            "paired_rack_bootstrap_95_interval":
                _interval(differences, 26001 if opponent == "step49" else 26002,
                          samples),
            "baseline_invalid_actor_shots": invalid_base,
            "candidate_invalid_actor_shots": invalid_cand,
            "baseline_endings": dict(Counter(row["ending"] for row in base_rows)),
            "candidate_endings": dict(Counter(row["ending"] for row in cand_rows)),
            "cohort_seat_deltas": {
                f"{kind}/seat{seat}": round(mean(
                    cand[kind, seed, opponent, seat]["reward"] -
                    base[kind, seed, opponent, seat]["reward"]
                    for this_kind, seed in racks if this_kind == kind), 6)
                for kind in KINDS for seat in (0, 1)
            },
        }
    direct, search = arms["step49"], arms["search24"]
    if stage == "dev":
        criteria = {
            "no_gross_direct_regression": direct["candidate_minus_baseline"] >= -0.10,
            "no_gross_search_regression": search["candidate_minus_baseline"] >= -0.10,
            "at_most_one_extra_invalid_per_arm": all(
                arm["candidate_invalid_actor_shots"] <=
                arm["baseline_invalid_actor_shots"] + 1 for arm in arms.values()),
        }
        label = "development_screen"
    else:
        criteria = {
            "candidate_direct_step49_win_rate_above_half":
                direct["candidate_win_rate"] > 0.5,
            "direct_paired_95_lower_above_zero":
                direct["paired_rack_bootstrap_95_interval"][0] > 0,
            "search24_point_gain_nonnegative":
                search["candidate_minus_baseline"] >= 0,
            "search24_paired_95_lower_above_minus_0_05":
                search["paired_rack_bootstrap_95_interval"][0] >= -0.05,
            "no_actor_invalid_regression": all(
                arm["candidate_invalid_actor_shots"] <=
                arm["baseline_invalid_actor_shots"] for arm in arms.values()),
            "no_negative_cohort_or_seat_delta": all(
                value >= 0 for arm in arms.values()
                for value in arm["cohort_seat_deltas"].values()),
        }
        label = "promotion_gate"
    return {"stage": stage, "racks": len(identities(stage)),
            "games_per_checkpoint": len(expected), "opponents": arms,
            label: {"passed": all(criteria.values()), "criteria": criteria}}


def task_map(client: Client, bench_id: str, stage: str) -> tuple[dict[str, tuple], str]:
    spec = client.specs.retrieve(bench_id)
    if spec.name != SPEC_NAMES[stage] or \
            list(client.specs.tasks.list(bench_id, split="train", limit=1)):
        raise RuntimeError("Wrong gate spec or unexpected training task")
    expected = set(game_identities(stage))
    mapping = {}
    seen = set()
    runtime_ids = set()
    tasks = list(client.specs.tasks.list(bench_id))
    for item in tasks:
        match = TASK_LABEL.fullmatch(item.label or "")
        if match is None:
            raise RuntimeError("Gate task label differs from frozen manifest")
        identity = match[2], int(match[3]), match[4], int(match[5])
        expected_task = task_spec(stage, *identity)
        if (match[1] != stage or identity not in expected or identity in seen or
                not item.task_id or item.task_id in mapping or
                item.split != "test" or not item.runtime_id or
                item.run_command != expected_task.run_command or
                (set(item.env_vars or {}) != ({SECRET_NAME} if identity[2] == "step49"
                                               else set())) or
                (identity[2] == "step49" and
                 getattr(item.env_vars[SECRET_NAME], "secret_ref", None) != SECRET_NAME)):
            raise RuntimeError("Gate task identity, runtime, or secret changed")
        mapping[item.task_id] = identity
        seen.add(identity)
        runtime_ids.add(item.runtime_id)
    if seen != expected or len(tasks) != GAME_COUNTS[stage] or len(runtime_ids) != 1:
        raise RuntimeError("Gate spec lacks exact opponent, opening, and seat pairs")
    runtime_id = next(iter(runtime_ids))
    runtimes = [row for row in client.specs.runtimes.list(bench_id)
                if row.runtime_id == runtime_id]
    if len(runtimes) != 1 or not runtimes[0].content_hash:
        raise RuntimeError("Gate spec has no verifiable runtime content hash")
    return mapping, runtimes[0].content_hash


def read_run(client: Client, stage: str, bench_id: str, run_id: str,
             checkpoint_id: str, training_id: str, *, workers: int = 8) -> dict:
    """Reject mixed specs, options, source checkpoints, and incomplete games."""
    if workers < 1:
        raise ValueError("workers must be positive")
    run = client.evals.runs.retrieve(run_id)
    count = GAME_COUNTS[stage]
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != bench_id or run.base_model_slug != MODEL or
            run.parent_checkpoint_id != checkpoint_id or
            run.training_run_id != training_id or run.deployment_id is not None or
            selection is None or selection.split != "test" or
            selection.available_task_count != count or
            selection.selected_task_count != count or run.total_rollouts != count):
        raise RuntimeError("Gate evaluation has wrong model, checkpoint, or task selection")
    if run.options is None or any(getattr(run.options, name, None) != value
                                  for name, value in INFERENCE.items()):
        raise RuntimeError("Gate evaluation inference options changed")
    source = client.rl.runs.retrieve(training_id)
    checkpoints = list(client.rl.checkpoints.list(training_id))
    checkpoint = next((row for row in checkpoints
                       if row.checkpoint_id == checkpoint_id), None)
    if (source.agent_id != PROJECT_ID or source.base_model_slug != MODEL or
            checkpoint is None or checkpoint.training_run_id != training_id or
            checkpoint.base_model_slug != MODEL or not checkpoint.is_deployable):
        raise RuntimeError("Gate evaluation checkpoint lacks verified source")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != count or progress.terminal_rollouts != count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != count or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise RuntimeError("Gate evaluation has missing, failed, or ungraded games")
    mapping, runtime_hash = task_map(client, bench_id, stage)
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if (len(rewards) != count or len({row.task_id for row in rewards}) != count or
            len({row.trajectory_id for row in rewards}) != count or
            any(row.task_id not in mapping for row in rewards)):
        raise RuntimeError("Gate evaluation has duplicate or missing native rewards")

    def one(item: object) -> dict:
        kind, seed, opponent, seat = mapping[item.task_id]
        actor = client.trajectories.retrieve(item.trajectory_id,
                                             include_steps=True,
                                             include_reward_components=True)
        components = actor.reward_components or []
        if len(components) != 1:
            raise RuntimeError("Native actor lacks one game reward")
        try:
            explanation = json.loads(components[0].explanation)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Native actor lacks a valid game explanation") from exc
        fixed_id = explanation.get("fixed_trajectory_id")
        fixed = (client.trajectories.retrieve(fixed_id, include_steps=True)
                 if opponent == "step49" and isinstance(fixed_id, str) else None)
        return audit_case(item, actor, fixed, stage=stage, kind=kind,
                          seed=seed, opponent=opponent, seat=seat)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(one, rewards))
    if len({(row["kind"], row["seed"], row["opponent"], row["seat"])
            for row in rows}) != count:
        raise RuntimeError("Audited games lack exact paired identities")
    if abs(_number(run.reward_mean, "run mean") - mean(row["reward"] for row in rows)) > 1e-5:
        raise RuntimeError("Run mean differs from native terminal rewards")
    if (live.final_reward_mean is not None and
            abs(_number(live.final_reward_mean, "progress mean") - run.reward_mean) > 1e-5):
        raise RuntimeError("Progress mean differs from native terminal rewards")
    return {"run_id": run_id, "stage": stage, "bench_id": bench_id,
            "checkpoint_id": checkpoint_id, "training_id": training_id,
            "model": MODEL, "options": INFERENCE,
            "runtime_content_hash": runtime_hash,
            "native_env_done_games": len(rows), "rows": rows}


def compare_runs(baseline: dict, candidate: dict, *, samples: int = BOOTSTRAP_SAMPLES) -> dict:
    if baseline.get("checkpoint_id") != BASELINE_CHECKPOINT_ID or \
            candidate.get("checkpoint_id") in (None, BASELINE_CHECKPOINT_ID):
        raise RuntimeError("Gate requires exact step49 control and a new candidate")
    for key in ("stage", "bench_id", "model", "options", "runtime_content_hash",
                "native_env_done_games"):
        if baseline.get(key) != candidate.get(key):
            raise RuntimeError(f"Gate runs disagree on {key}")
    return summarize_pair(baseline["stage"], baseline["rows"],
                          candidate["rows"], samples=samples)
