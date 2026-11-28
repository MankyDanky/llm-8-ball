"""Paired post-break Claude/GPT matches against trained Qwen on v3 shots."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from trajectory import BenchmarkSpec, Client, SecretRef, TaskSpec
from trajectory.lib import DockerfileBuild, push, start_task_diagnostic
from trajectory.lib.platform_links import PlatformLinks
from match_cloud_v4.harness import MAX_SHOTS
from match_cloud_v4.snapshots import verify_snapshots


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "match_cloud_v4"
STATE = ROOT / ".trajectory-match-v4-state.json"
PROJECT_ID = "agt_3cba480f6c9941af8108360e76ac4be5"
ORG_KEY = "sf-hackathon"
SPEC_NAME = "eight-ball-v4-post-break-match-vs-trained-qwen"
SECRET_NAME = "POOL_MATCH_ORG_KEY"
MODELS = {"claude": "anthropic/claude-sonnet-5.5",
          "gpt": "openai/gpt-6.1-sol"}
RACK_SEEDS = 50
GAME_COUNT = RACK_SEEDS * 2
OPTIONS = {
    "reasoning_effort": "minimal",
    "max_output_tokens_per_turn": 4096,
    "max_output_tokens_per_trajectory": 65536,
    "max_turns_per_trajectory": 100,
    "trajectory_timeout_seconds": 1800,
    "val_max_concurrent_trajectories": 8,
    "temperature": 0.0,
    "top_p": 1.0,
}


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(**items) -> None:
    current = state()
    deployment_changed = ("deployment_id" in items and
                          current.get("deployment_id") != items["deployment_id"])
    if deployment_changed:
        current.pop("bench_id", None)
        current.pop("bench_deployment_id", None)
        current.pop("diagnostic_ids", None)
    if deployment_changed or ("bench_id" in items and
                              current.get("bench_id") != items["bench_id"]):
        for name in MODELS:
            current.pop(f"{name}_eval_id", None)
    current.update(items)
    STATE.write_text(json.dumps(current, indent=2) + "\n")


def prepare_runtime() -> None:
    """Keep the evaluated post-break benchmark byte-for-byte frozen.

    New checkpoint comparisons change only the deployment task variable. A
    fresh copy from the editable gameplay source could silently change the
    prompt or physics and invalidate the historical paired comparison.
    """
    verify_snapshots()
    for package, names in {
        "physics_v2": ("engine.py", "generate.py", "tasks.jsonl"),
        "physics_v3": ("__init__.py", "planner.py", "prompt.py", "schema.py"),
        "play": ("server.py",),
    }.items():
        for name in names:
            if not (RUNTIME / package / name).is_file():
                raise RuntimeError(f"Frozen match runtime is missing {package}/{name}")


def task(seed: int, actor_seat: int, deployment_id: str,
         *, with_runtime: bool = False) -> TaskSpec:
    data = dict(
        name=f"v4-post-break-seed-{seed:02d}-seat-{actor_seat}",
        split="test",
        run_command=f"python -u /app/harness.py --seed {seed} --actor-seat {actor_seat}",
        env_vars={"POOL_MATCH_ORG_KEY": SecretRef(secret_ref=SECRET_NAME),
                  "POOL_BOT_DEPLOYMENT_ID": deployment_id},
        tags=["8-ball", "post-break-match", "v3-controls", "trained-qwen-opponent"],
    )
    if with_runtime:
        data["runtime"] = DockerfileBuild("Dockerfile")
    return TaskSpec(**data)


def key(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"sf-hackathon/{SPEC_NAME}/{value}"))


def summarize_matches(rows: list[tuple[float, dict]]) -> dict:
    """Validate complete paired racks and summarize actor-versus-Qwen outcomes."""
    expected = {(seed, seat) for seed in range(RACK_SEEDS) for seat in (0, 1)}
    snapshot_hashes = {item["seed"]: item["state_sha256"]
                       for item in verify_snapshots()}
    seen = {}
    endings = Counter()
    terminal_outcomes = Counter()
    for reward, summary in rows:
        identity = summary["seed"], summary["actor_seat"]
        if identity not in expected or identity in seen:
            raise ValueError(f"Unexpected or repeated match identity: {identity}")
        if (summary.get("opening") != "neutral_post_break_v4" or
                summary.get("snapshot_sha256") != snapshot_hashes[identity[0]]):
            raise ValueError(f"Wrong frozen post-break state for {identity}")
        if reward not in {0.0, 0.5, 1.0}:
            raise ValueError(f"Invalid match reward for {identity}: {reward}")
        winner = summary["winner"]
        expected_reward = 0.5 if winner is None else float(winner == identity[1])
        if reward != expected_reward:
            raise ValueError(f"Match reward disagrees with winner for {identity}")
        ending = summary["ending"]
        if ending not in {"eight_ball", "invalid_actor_shot", "invalid_qwen_shot",
                          "shot_limit"}:
            raise ValueError(f"Unexpected match ending for {identity}: {ending}")
        if (ending == "shot_limit") != (winner is None):
            raise ValueError(f"Match ending disagrees with winner for {identity}")
        if ending == "invalid_actor_shot" and winner == identity[1]:
            raise ValueError(f"Invalid actor shot cannot win match {identity}")
        if ending == "invalid_qwen_shot" and winner != identity[1]:
            raise ValueError(f"Invalid Qwen shot must award match {identity} to actor")
        terminal = summary.get("terminal_shot")
        if ending == "eight_ball":
            if not isinstance(terminal, dict) or terminal.get("player") not in (0, 1):
                raise ValueError(f"Missing terminal 8-ball shot for {identity}")
            if any(not isinstance(terminal.get(name), bool)
                   for name in ("foul", "scratch", "early_eight")):
                raise ValueError(f"Malformed terminal 8-ball flags for {identity}")
            if winner != (1 - terminal["player"] if terminal["foul"]
                          else terminal["player"]):
                raise ValueError(f"Terminal 8-ball foul disagrees with winner for {identity}")
            if summary["shots"] == 1 and not terminal["foul"]:
                raise ValueError(f"A legal one-shot 8 is impossible from post-break state {identity}")
            shooter = "actor" if terminal["player"] == identity[1] else "qwen"
            if terminal["foul"]:
                reason = ("scratch_on_eight" if terminal["scratch"] else
                          "early_eight" if terminal["early_eight"] else
                          "other_foul_on_eight")
            else:
                reason = "legal_eight"
            terminal_outcomes[f"{shooter}_{reason}"] += 1
            if terminal["early_eight"] and terminal["scratch"]:
                terminal_outcomes[f"{shooter}_early_eight_and_scratch"] += 1
        elif terminal is not None:
            raise ValueError(f"Non-8-ball ending has terminal shot for {identity}")
        if not 0 <= summary["shots"] <= MAX_SHOTS:
            raise ValueError(f"Invalid shot count for {identity}")
        if ending == "shot_limit" and summary["shots"] != MAX_SHOTS:
            raise ValueError(f"Shot-limit match {identity} ended after fewer than {MAX_SHOTS} shots")
        seen[identity] = (reward, summary)
        endings[ending] += 1
    missing = expected - seen.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} paired matches; first: {min(missing)}")

    values = [reward for reward, _ in seen.values()]
    rack_scores = [(seen[seed, 0][0] + seen[seed, 1][0]) / 2
                   for seed in range(RACK_SEEDS)]
    rng = random.Random(20261125)
    bootstrap = sorted(sum(rng.choices(rack_scores, k=RACK_SEEDS)) / RACK_SEEDS
                       for _ in range(5000))
    summaries = [summary for _, summary in seen.values()]
    rack_outcomes = Counter(
        ("actor_sweep" if seen[seed, 0][0] == seen[seed, 1][0] == 1.0 else
         "qwen_sweep" if seen[seed, 0][0] == seen[seed, 1][0] == 0.0 else
         "split" if {seen[seed, 0][0], seen[seed, 1][0]} == {0.0, 1.0} else
         "draw_involved")
        for seed in range(RACK_SEEDS)
    )
    return {
        "games": len(values),
        "actor_wins": values.count(1.0),
        "qwen_wins": values.count(0.0),
        "draws": values.count(0.5),
        "by_actor_seat": {
            str(seat): {
                "actor_wins": sum(seen[seed, seat][0] == 1.0
                                  for seed in range(RACK_SEEDS)),
                "qwen_wins": sum(seen[seed, seat][0] == 0.0
                                 for seed in range(RACK_SEEDS)),
                "draws": sum(seen[seed, seat][0] == 0.5
                             for seed in range(RACK_SEEDS)),
            }
            for seat in (0, 1)
        },
        "actor_match_score": round(sum(values) / len(values), 4),
        "rack_bootstrap_95_percent_interval": [round(bootstrap[125], 4),
                                                round(bootstrap[4874], 4)],
        "paired_rack_outcomes": dict(rack_outcomes),
        "endings": dict(endings),
        "terminal_eight_outcomes": dict(terminal_outcomes),
        "one_shot_games": sum(item["shots"] == 1 for item in summaries),
        "one_shot_legal_eight_wins": sum(
            item["shots"] == 1 and item["ending"] == "eight_ball" and
            not item["terminal_shot"]["foul"] for item in summaries),
        "open_group_finishes": sum(item["groups"] == ["open", "open"]
                                   for item in summaries),
        "mean_shots": round(sum(item["shots"] for item in summaries) / len(summaries), 2),
        "actor_fouls": sum(item["actor_fouls"] for item in summaries),
        "qwen_fouls": sum(item["qwen_fouls"] for item in summaries),
        "actor_called_pots": sum(item["actor_called_pots"] for item in summaries),
        "qwen_called_pots": sum(item["qwen_called_pots"] for item in summaries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["diagnose", "upload", "eval", "status", "report"])
    parser.add_argument("--deployment-id", help="Deployment of the v3-trained Qwen opponent")
    args = parser.parse_args()
    client = Client()
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG_KEY:
        raise RuntimeError(f"Expected Trajectory organization {ORG_KEY}, got {organization}")
    links = PlatformLinks.from_client(client)

    if args.command in {"diagnose", "upload"}:
        if not args.deployment_id:
            parser.error("--deployment-id is required to build v4 post-break matches")
        prepare_runtime()
    if args.command == "diagnose":
        diagnostics = {}
        for seat in (0, 1):
            receipt = start_task_diagnostic(
                client, task(0, seat, args.deployment_id, with_runtime=True), agent_id=PROJECT_ID,
                root=RUNTIME, base_model_slug=MODELS["claude"],
                options={name: value for name, value in OPTIONS.items()
                         if not name.startswith("val_")},
            )
            diagnostics[str(seat)] = receipt.benchmark_diagnostic_id
            print("Diagnostic seat", seat, "submitted:",
                  receipt.benchmark_diagnostic_id, flush=True)
        save(diagnostic_ids=diagnostics, deployment_id=args.deployment_id)
        return
    if args.command == "upload":
        spec = BenchmarkSpec(
            name=SPEC_NAME,
            description=("Balanced 100-game post-break 8-ball matches from 50 frozen, "
                         "distinct, physically simulated neutral legal-break states; "
                         "both seats use the same full-control v3 shots, pool physics, and "
                         "rules. Claude or GPT plays a fixed deployed v3-trained Qwen."),
            runtime=DockerfileBuild("Dockerfile"),
            tasks=[task(seed, seat, args.deployment_id)
                   for seed in range(RACK_SEEDS) for seat in (0, 1)],
        )
        receipt = push(client, spec, agent_id=PROJECT_ID, root=RUNTIME, build_images=True)
        save(bench_id=receipt.bench_id, deployment_id=args.deployment_id,
             bench_deployment_id=args.deployment_id)
        print("Match spec:", receipt.bench_id, links.spec(PROJECT_ID, receipt.bench_id), flush=True)
        readiness = client.specs.retrieve_readiness(receipt.bench_id)
        if not readiness.ready:
            raise RuntimeError(f"Match spec is not ready: {readiness}")
        return

    saved = state()
    if args.command == "eval":
        if (not saved.get("bench_id") or not saved.get("deployment_id") or
                saved.get("bench_deployment_id") != saved["deployment_id"]):
            raise RuntimeError("Upload the match spec for the current deployment first")
        if args.deployment_id and args.deployment_id != saved["bench_deployment_id"]:
            raise RuntimeError("The requested deployment differs from the uploaded spec")
        for name, slug in MODELS.items():
            existing = saved.get(f"{name}_eval_id")
            if existing:
                print(name, "already submitted:", existing, links.evaluation(existing))
                continue
            receipt = client.evals.create(
                bench_id=saved["bench_id"], base_model_slug=slug,
                task_split="test", options=OPTIONS,
                display_name=f"8-ball v4 post-break: {name} vs trained Qwen ({GAME_COUNT} games)",
                idempotency_key=key("eval/" + name + "/" + saved["bench_id"]),
            )
            save(**{f"{name}_eval_id": receipt.eval_run_id})
            print(name, "match eval:", receipt.eval_run_id,
                  links.evaluation(receipt.eval_run_id), flush=True)
        return

    for seat, diagnostic_id in saved.get("diagnostic_ids", {}).items():
        progress = client.diagnostics.get_status(diagnostic_id)
        print("Diagnostic seat", seat, diagnostic_id, progress.status)
        if progress.status in {"completed", "failed", "cancelled"}:
            report = client.diagnostics.get_diagnostics(diagnostic_id)
            for item in report.tasks:
                print(" ", item.status, item.termination_reason, item.reward, item.failure)
    for name in MODELS:
        if run_id := saved.get(f"{name}_eval_id"):
            result = client.evals.runs.retrieve(run_id)
            progress = client.evals.runs.progress(run_id)
            print(name, run_id, result.status, result.reward_mean,
                  "scored", progress.live.scored_rollouts if progress.live else None,
                  "failed", progress.live.failed_rollouts if progress.live else None,
                  "remaining", progress.remaining_rollouts, links.evaluation(run_id))
    if args.command != "report":
        return
    for name in MODELS:
        run_id = saved.get(f"{name}_eval_id")
        if not run_id or client.evals.runs.retrieve(run_id).status != "completed":
            raise RuntimeError(f"{name} match run is not complete")
        progress = client.evals.runs.progress(run_id)
        live = progress.live
        if (progress.total_rollouts != GAME_COUNT or progress.remaining_rollouts != 0 or
                live is None or live.scored_rollouts != GAME_COUNT or
                live.failed_rollouts != 0 or live.cancelled_rollouts != 0):
            raise RuntimeError(f"{name} match run has incomplete or failed games: {progress}")
        rewards = list(client.evals.rewards.list_trajectory_rewards(run_id))
        if len(rewards) != GAME_COUNT:
            raise RuntimeError(f"{name} has {len(rewards)} rewards for {GAME_COUNT} games")
        rows = []
        for item in rewards:
            trajectory = client.trajectories.retrieve(item.trajectory_id,
                                                       include_reward_components=True)
            if trajectory.termination_reason != "ENV_DONE":
                raise RuntimeError(f"{name} game {item.trajectory_id} ended with "
                                   f"{trajectory.termination_reason}")
            component = next((part for part in trajectory.reward_components
                              if part.name == "match_result"), None)
            if not component or not component.explanation:
                raise RuntimeError(f"{name} game {item.trajectory_id} lacks match summary")
            if component.value != item.reward:
                raise RuntimeError(f"{name} game {item.trajectory_id} has inconsistent native reward")
            rows.append((item.reward, json.loads(component.explanation)))
        print(name, json.dumps(summarize_matches(rows)),
              "link", links.evaluation(run_id), flush=True)


if __name__ == "__main__":
    main()
