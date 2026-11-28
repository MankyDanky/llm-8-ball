"""Medium-reasoning sensitivity study on the unchanged, uploaded v11 break spec.

`check` is local. `smoke` and `full` are separate, idempotent cloud submissions.
The full launch requires clean paired smoke grades and a conservative cost gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from trajectory import Client
from trajectory.lib.platform_links import PlatformLinks

from match_cloud_break_v11.openings import RACKS, verify_openings
from match_cloud_break_v11.report import ENDINGS, MAX_SHOTS, summarize_matches
from match_cloud_break_v11_run import (
    CHECKPOINT_ID, DEPLOYMENT_ID, FROZEN_SHA256, GAME_COUNT, MODELS, OPTIONS,
    ORG_KEY, PROJECT_ID, read_state as read_v11_state, prepare_runtime,
    require_organization, verify_deployment, verify_spec,
)


STATE = Path(__file__).with_name(".trajectory-match-break-v11-medium-state.json")
BENCH_ID = "bm_d8d99b64d0944de78d49c3d0f2a976b5"
RUNTIME_CONTENT_HASH = "56d67a2d331dce8ac43acd39c002e9b59ebd6e58d7b34d9d9d433af18fd4240f"
SMOKE_GAMES = 2  # Identical task IDs across models; full eval covers both seats.
MEDIUM_OPTIONS = OPTIONS | {"reasoning_effort": "medium"}
SMOKE_OPTIONS = MEDIUM_OPTIONS | {"val_num_tasks": SMOKE_GAMES}
RESERVE_USD = 250.0  # $150 for ongoing training/gates plus $100 margin.


def check_local() -> dict:
    digest = prepare_runtime()
    source = read_v11_state()
    if (digest != FROZEN_SHA256 or source.get("bench_id") != BENCH_ID or
            source.get("deployment_id") != DEPLOYMENT_ID or
            source.get("runtime_sha256") != digest):
        raise RuntimeError("Medium study no longer refers to the frozen v11 source")
    if len(verify_openings()) != RACKS:
        raise RuntimeError("Frozen opening count changed")
    return {"bench_id": BENCH_ID, "runtime_sha256": digest,
            "runtime_content_hash": RUNTIME_CONTENT_HASH,
            "qwen_checkpoint_id": CHECKPOINT_ID,
            "models": MODELS, "smoke_games_per_model": SMOKE_GAMES,
            "full_games_per_model": GAME_COUNT,
            "medium_options": MEDIUM_OPTIONS, "smoke_options": SMOKE_OPTIONS}


def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def write_state(state: dict) -> None:
    temporary = STATE.with_name(STATE.name + ".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, STATE)


def launch_key(scope: str, model: str) -> str:
    if scope not in ("smoke", "full") or model not in MODELS:
        raise ValueError("Unknown scope or model")
    options = SMOKE_OPTIONS if scope == "smoke" else MEDIUM_OPTIONS
    identity = (ORG_KEY, BENCH_ID, RUNTIME_CONTENT_HASH, DEPLOYMENT_ID,
                scope, MODELS[model], json.dumps(options, sort_keys=True))
    return str(uuid5(NAMESPACE_URL, "/".join(identity)))


def verify_cloud(client: Client) -> dict[str, tuple[int, int]]:
    require_organization(client)
    verify_deployment(client)
    if not client.specs.retrieve_readiness(BENCH_ID).ready:
        raise RuntimeError("Frozen v11 benchmark is not ready")
    mapping, runtime_hash = verify_spec(client, BENCH_ID)
    if runtime_hash != RUNTIME_CONTENT_HASH:
        raise RuntimeError("Uploaded v11 runtime content hash changed")
    available = {row.base_model_slug: row for row in client.evals.list_options().models}
    for slug in MODELS.values():
        effort = available[slug].options["reasoning_effort"].choices
        if "medium" not in effort:
            raise RuntimeError(f"{slug} does not support medium reasoning")
    return mapping


def _smoke_summary(reward: float, summary: dict) -> None:
    """Check native game coherence for the capped two-task smoke run."""
    seed, seat = summary.get("seed"), summary.get("actor_seat")
    opening = verify_openings().get(seed)
    if (opening is None or seat not in (0, 1) or isinstance(seat, bool) or
            summary.get("opening") != opening["opening"] or
            summary.get("rack_sha256") != opening["state_sha256"] or
            summary.get("rack_geometry_sha256") != opening["geometry_sha256"] or
            summary.get("rack_parameters") != opening["rack_parameters"] or
            summary.get("first_attempt_phase") != "break"):
        raise ValueError("Smoke trajectory did not start from its frozen break rack")
    shots, ending, winner = summary.get("shots"), summary.get("ending"), summary.get("winner")
    if (type(shots) is not int or not 0 <= shots <= MAX_SHOTS or
            ending not in ENDINGS or winner not in (0, 1, None) or
            isinstance(winner, bool) or
            reward != (0.5 if winner is None else float(winner == seat)) or
            (ending == "shot_limit") != (winner is None) or
            (ending == "shot_limit" and shots != MAX_SHOTS)):
        raise ValueError("Smoke native reward, winner, or ending is contradictory")
    if shots:
        if (summary.get("first_shot_phase") != "break" or
                summary.get("break_shooter") != 0 or
                type(summary.get("break_foul")) is not bool or
                summary.get("break_winner_after") not in (0, 1, None)):
            raise ValueError("Smoke lacks a legal first break transition")
        potted = summary.get("break_pocketed")
        if (not isinstance(potted, list) or len(potted) != len(set(potted)) or
                any(type(ball) is not str or ball not in
                    {"cue", *(str(i) for i in range(1, 16))}
                    for ball in potted) or
                ("8" in potted) != (summary["break_winner_after"] is not None)):
            raise ValueError("Smoke break pocket record is malformed")
        if "8" in potted and (summary["break_winner_after"] !=
                              (1 if summary["break_foul"] else 0) or
                              ending != "eight_ball" or shots != 1):
            raise ValueError("Smoke 8-on-break finish is contradictory")
    elif (not ending.startswith("invalid_") or
          summary.get("first_shot_phase") is not None or
          summary.get("break_shooter") is not None):
        raise ValueError("Unplayed smoke game has a break transition")
    if ending.startswith("invalid_"):
        expected = 1 - seat if ending == "invalid_actor_shot" else seat
        if not summary.get("invalid") or winner != expected:
            raise ValueError("Smoke invalid-shot result is contradictory")
    elif summary.get("invalid") is not None:
        raise ValueError("Smoke noninvalid game has parser error")
    terminal = summary.get("terminal_shot")
    if ending == "eight_ball":
        if (not isinstance(terminal, dict) or terminal.get("player") not in (0, 1) or
                type(terminal.get("foul")) is not bool or
                type(terminal.get("scratch")) is not bool or
                type(terminal.get("early_eight")) is not bool or
                type(terminal.get("called_eight")) is not bool or
                terminal.get("phase_before") not in ("break", "regular") or
                not isinstance(terminal.get("pocketed"), list) or
                "8" not in terminal["pocketed"] or
                winner != (1 - terminal["player"] if terminal["foul"] else
                           terminal["player"]) or
                (shots == 1) != (terminal["phase_before"] == "break")):
            raise ValueError("Smoke terminal 8-ball record is contradictory")
    elif terminal is not None:
        raise ValueError("Smoke non-8 game has terminal 8-ball record")
    if summary.get("groups") not in (["open", "open"], ["solids", "stripes"],
                                     ["stripes", "solids"]):
        raise ValueError("Smoke group assignment is invalid")
    for field in ("actor_fouls", "qwen_fouls", "actor_called_pots", "qwen_called_pots"):
        value = summary.get(field)
        if type(value) is not int or not 0 <= value <= shots:
            raise ValueError(f"Smoke {field} count is invalid")


def audit_run(client: Client, run_id: str, model: str, scope: str,
              task_ids: dict[str, tuple[int, int]], *, minimal: bool = False) -> dict:
    count = GAME_COUNT if scope == "full" else SMOKE_GAMES
    options = OPTIONS if minimal else MEDIUM_OPTIONS if scope == "full" else SMOKE_OPTIONS
    run = client.evals.runs.retrieve(run_id)
    selection = run.task_selection
    if (run.status != "completed" or run.agent_id != PROJECT_ID or
            run.bench_id != BENCH_ID or run.base_model_slug != MODELS[model] or
            run.deployment_id is not None or run.parent_checkpoint_id is not None or
            run.training_run_id is not None or selection is None or
            selection.split != "test" or selection.available_task_count != GAME_COUNT or
            selection.selected_task_count != count or run.total_rollouts != count or
            (selection.max_samples != (None if scope == "full" else count)) or
            run.options is None or
            {name: getattr(run.options, name, None) for name in options} != options):
        raise ValueError(f"Evaluation {run_id} differs from the pinned {scope} configuration")
    progress = client.evals.runs.progress(run_id)
    live = progress.live
    if (progress.total_rollouts != count or progress.terminal_rollouts != count or
            progress.remaining_rollouts != 0 or live is None or
            live.scored_rollouts != count or live.failed_rollouts != 0 or
            live.cancelled_rollouts != 0 or live.running_rollouts != 0 or
            live.waiting_rollouts != 0 or live.awaiting_result_rollouts != 0):
        raise ValueError(f"Evaluation {run_id} lacks {count} clean native grades")
    rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
    if len(rewards) != count:
        raise ValueError(f"Evaluation {run_id} has {len(rewards)} native rewards")
    by_task: dict[str, float] = {}
    seen_trajectories: set[str] = set()
    rows: list[tuple[float, dict]] = []
    for item in rewards:
        if (item.task_id not in task_ids or item.task_id in by_task or
                not item.trajectory_id or item.trajectory_id in seen_trajectories or
                type(item.reward) not in (int, float) or
                not math.isfinite(item.reward) or item.reward not in (0.0, 0.5, 1.0)):
            raise ValueError("Repeated or invalid native reward")
        seen_trajectories.add(item.trajectory_id)
        trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                  include_reward_components=True)
        components = [part for part in trajectory.reward_components or []
                      if part.name == "match_result"]
        if (trajectory.status != "completed" or
                trajectory.termination_reason != "ENV_DONE" or
                trajectory.task_id != item.task_id or trajectory.reward != item.reward or
                len(components) != 1 or components[0].value != item.reward or
                not components[0].explanation):
            raise ValueError(f"Trajectory {item.trajectory_id} lacks native game outcome")
        summary = json.loads(components[0].explanation)
        if (not isinstance(summary, dict) or
                (summary.get("seed"), summary.get("actor_seat")) != task_ids[item.task_id]):
            raise ValueError("Native match identity differs from task")
        by_task[item.task_id] = float(item.reward)
        rows.append((float(item.reward), summary))
    if scope == "full":
        details = summarize_matches(rows)
    else:
        for reward, summary in rows:
            _smoke_summary(reward, summary)
        details = {"games": count,
                   "selected_tasks": [{"task_id": task_id,
                                       "seed": task_ids[task_id][0],
                                       "actor_seat": task_ids[task_id][1]}
                                      for task_id in sorted(by_task)],
                   "actor_wins": sum(value == 1 for value in by_task.values()),
                   "qwen_wins": sum(value == 0 for value in by_task.values()),
                   "draws": sum(value == 0.5 for value in by_task.values())}
    mean = sum(by_task.values()) / count
    if (run.reward_mean is None or abs(run.reward_mean - mean) > 0.0001 or
            (live.final_reward_mean is not None and
             abs(live.final_reward_mean - run.reward_mean) > 0.0001)):
        raise ValueError("Evaluation mean differs from native game grades")
    return {"run_id": run_id, "model": MODELS[model], "scope": scope,
            "reasoning_effort": options["reasoning_effort"],
            "native_games": count, "details": details, "task_rewards": by_task}


def _costs(client: Client) -> tuple[float, dict[str, float]]:
    items, offset = [], 0
    while True:
        page = client.billing.list_run_costs(limit=50, offset=offset)
        items.extend(page.items)
        if len(items) >= page.total or not page.items:
            break
        offset += len(page.items)
    by_id = {item.run_id: item.cents / 100 for item in items}
    return sum(by_id.values()), by_id


def budget_gate(client: Client, state: dict, *, ceiling: float = 1000.0,
                reserve: float = RESERVE_USD,
                models: tuple[str, ...] = tuple(MODELS)) -> dict:
    """Use posted smoke and minimal costs with a 3x factor before full launch."""
    posted, by_id = _costs(client)
    projected = 0.0
    per_model = {}
    baseline_ids = read_v11_state().get("evals", {})
    for name in models:
        smoke_id = state.get("smoke", {}).get(name)
        if not smoke_id or by_id.get(smoke_id, 0) <= 0:
            raise RuntimeError(f"Posted billing for {name} medium smoke is unavailable")
        baseline_id = baseline_ids.get(name)
        if not baseline_id or by_id.get(baseline_id, 0) <= 0:
            raise RuntimeError(f"Posted billing for {name} minimal full run is unavailable")
        estimate = max(by_id[smoke_id] * GAME_COUNT / SMOKE_GAMES,
                       by_id[baseline_id]) * 3
        per_model[name] = round(estimate, 2)
        projected += estimate
    if posted + projected + reserve > ceiling:
        raise RuntimeError(f"Medium full-run budget gate failed: posted ${posted:.2f} + "
                           f"projected ${projected:.2f} + reserve ${reserve:.2f} "
                           f"> ceiling ${ceiling:.2f}")
    return {"posted_usd": round(posted, 2), "projected_full_usd_with_3x_factor":
            round(projected, 2), "per_model_projection_usd": per_model,
            "reserve_usd": reserve, "ceiling_usd": ceiling}


def compare_full(medium: dict, minimal: dict,
                 task_ids: dict[str, tuple[int, int]]) -> dict:
    if medium["scope"] != "full" or minimal["scope"] != "full":
        raise ValueError("Sensitivity comparison requires full evaluations")
    left, right = medium["task_rewards"], minimal["task_rewards"]
    if set(left) != set(right) or len(left) != GAME_COUNT:
        raise ValueError("Medium and minimal evaluations cover different tasks")
    paired: dict[int, dict[int, float]] = {}
    for task_id in left:
        seed, seat = task_ids[task_id]
        paired.setdefault(seed, {})[seat] = left[task_id] - right[task_id]
    if len(paired) != RACKS or any(set(seats) != {0, 1} for seats in paired.values()):
        raise ValueError("Sensitivity comparison lacks paired racks")
    deltas = [(seats[0] + seats[1]) / 2 for _, seats in sorted(paired.items())]
    rng = random.Random(20261126)
    bootstrap = sorted(sum(rng.choices(deltas, k=RACKS)) / RACKS for _ in range(5000))
    return {"minimal_eval_id": minimal["run_id"], "medium_eval_id": medium["run_id"],
            "minimal_actor_wins": minimal["details"]["actor_wins"],
            "medium_actor_wins": medium["details"]["actor_wins"],
            "mean_actor_score_delta_medium_minus_minimal": round(sum(deltas) / RACKS, 4),
            "paired_rack_bootstrap_95_percent_interval":
                [round(bootstrap[125], 4), round(bootstrap[4874], 4)],
            "better_games": sum(left[key] > right[key] for key in left),
            "worse_games": sum(left[key] < right[key] for key in left),
            "tied_games": sum(left[key] == right[key] for key in left),
            "medium_details": medium["details"], "minimal_details": minimal["details"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "smoke", "full", "status",
                                            "report", "budget"))
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    args = parser.parse_args()
    local = check_local()
    if args.command == "check":
        print(json.dumps(local, indent=2))
        return
    client = Client()
    task_ids = verify_cloud(client)
    links = PlatformLinks.from_client(client)
    state = read_state()
    if state and (state.get("bench_id") != BENCH_ID or
                  state.get("runtime_sha256") != FROZEN_SHA256):
        raise RuntimeError("Medium study state points to another spec or runtime")
    state.setdefault("bench_id", BENCH_ID)
    state.setdefault("runtime_sha256", FROZEN_SHA256)
    names = MODELS if args.model == "all" else {args.model: MODELS[args.model]}
    source = read_v11_state().get("evals", {})

    if args.command == "budget":
        print(json.dumps(budget_gate(client, state), indent=2))
        return
    if args.command == "full":
        smoke = {}
        for name in MODELS:
            run_id = state.get("smoke", {}).get(name)
            if not run_id:
                raise RuntimeError(f"Run and audit {name} medium smoke first")
            smoke[name] = audit_run(client, run_id, name, "smoke", task_ids)
            baseline_id = source.get(name)
            if not baseline_id:
                raise RuntimeError(f"Minimal {name} baseline ID is missing")
            audit_run(client, baseline_id, name, "full", task_ids, minimal=True)
        identities = [set(item["task_rewards"]) for item in smoke.values()]
        if identities[0] != identities[1]:
            raise RuntimeError("Claude and GPT smoke runs used different rack tasks")
        remaining = tuple(name for name in names if name not in state.get("full", {}))
        if remaining:
            print(json.dumps(budget_gate(client, state, models=remaining),
                             indent=2), flush=True)
    if args.command in ("smoke", "full"):
        scope = args.command
        records = state.setdefault(scope, {})
        for name, slug in names.items():
            if name not in records:
                receipt = client.evals.create(
                    bench_id=BENCH_ID, base_model_slug=slug, task_split="test",
                    options=SMOKE_OPTIONS if scope == "smoke" else MEDIUM_OPTIONS,
                    display_name=f"8-ball varied-break {name} medium {scope} vs step-49 Qwen",
                    idempotency_key=launch_key(scope, name),
                )
                records[name] = receipt.eval_run_id
                write_state(state)
            print(scope, name, records[name], links.evaluation(records[name]), flush=True)
        return

    for scope in ("smoke", "full"):
        for name, run_id in state.get(scope, {}).items():
            if name not in names:
                continue
            run = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            live = progress.live
            print(scope, name, run_id, run.status,
                  "scored", live.scored_rollouts if live else None,
                  "failed", live.failed_rollouts if live else None,
                  "remaining", progress.remaining_rollouts,
                  links.evaluation(run_id), flush=True)
            if args.command == "report":
                medium = audit_run(client, run_id, name, scope, task_ids)
                if scope == "smoke":
                    print(json.dumps({k: v for k, v in medium.items()
                                      if k != "task_rewards"}, indent=2))
                else:
                    baseline_id = source.get(name)
                    if not baseline_id:
                        raise RuntimeError(f"Minimal {name} baseline ID is missing")
                    minimal = audit_run(client, baseline_id, name, "full", task_ids,
                                        minimal=True)
                    print(json.dumps(compare_full(medium, minimal, task_ids), indent=2))


if __name__ == "__main__":
    main()
