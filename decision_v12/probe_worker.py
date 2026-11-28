"""Explicit-submit calibration worker for the guarded two-probe protocol.

This is deliberately separate from the managed training spec. It makes three
actor deployment calls per case, then grades final and (for calibration only)
first probe against the pinned frozen step-49 continuation. Its reward is a
direct trajectory log, not a managed-eval native grade.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean

from trajectory import Client

from decision_v10.dataset import load_pilot_state
from decision_v11.constants import STEP49_DEPLOYMENT_ID
from decision_v11.opponent import _usage_number
from decision_v12.probe import PROTOCOL_ID, ProbeSession, _require_guard
from league_v4.opponents import Reply
from physics_v3.prompt import SYSTEM_PROMPT


ORG = "sf-hackathon"
PROJECT = "eight-ball-shot-selection"
CHECKPOINT = "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0"
MODEL = "Qwen/Qwen3.6-35B-A3B"
ACTOR_TOKEN_CAP = 1024


class DeploymentCalls:
    def __init__(self, client: Client, deployment_id: str, model_slug: str,
                 trajectory_id: str, *, actor: bool):
        self.client = client
        self.deployment_id = deployment_id
        self.model_slug = model_slug
        self.trajectory_id = trajectory_id
        self.actor = actor
        self.calls = 0
        self.latencies: list[float] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_reported_calls = 0

    def ask(self, messages: list[dict[str, str]]) -> Reply:
        start = time.perf_counter()
        try:
            completion = self.client.deployments.create_chat_completion(
                self.deployment_id,
                model=self.model_slug,
                messages=messages,
                x_trajectory_id=self.trajectory_id,
                disable_thinking=True,
                temperature=1.0 if self.actor else 0.0,
                top_p=1.0,
                max_tokens=ACTOR_TOKEN_CAP if self.actor else 4096,
            )
        finally:
            self.latencies.append(time.perf_counter() - start)
            self.calls += 1
        usage = getattr(completion, "usage", None)
        prompt = _usage_number(usage, "prompt_tokens", "input_tokens")
        output = _usage_number(usage, "completion_tokens", "output_tokens")
        if prompt is not None and output is not None:
            self.input_tokens += prompt
            self.output_tokens += output
            self.usage_reported_calls += 1
        choice = completion.choices[0]
        if choice.finish_reason not in (None, "stop"):
            raise RuntimeError(
                f"{'Actor' if self.actor else 'Frozen'} response ended "
                f"with {choice.finish_reason!r}")
        if not isinstance(choice.message.content, str):
            raise RuntimeError("Deployment returned non-text content")
        return Reply(choice.message.content, choice.finish_reason)

    def __call__(self, task: dict, user_text: str) -> Reply:
        del task
        if self.actor:
            raise RuntimeError("Actor requires the complete probe dialogue")
        return self.ask([{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user_text}])

    def metrics(self) -> dict:
        return {"calls": self.calls,
                "latencies_seconds": [round(value, 3) for value in self.latencies],
                "usage_reported_calls": self.usage_reported_calls,
                "prompt_tokens_when_reported": self.input_tokens,
                "completion_tokens_when_reported": self.output_tokens}


def _verified_deployment(client: Client) -> object:
    organization = client.organizations.retrieve_current()
    if organization["organization_key"] != ORG:
        raise RuntimeError(f"Expected Trajectory organization {ORG}")
    projects = [item for item in client.projects.list(search=PROJECT).items
                if item.name == PROJECT]
    if len(projects) != 1:
        raise RuntimeError(f"Expected one {PROJECT} project")
    deployment = client.deployments.retrieve(STEP49_DEPLOYMENT_ID)
    if (deployment.deployment_id != STEP49_DEPLOYMENT_ID or
            deployment.agent_id != projects[0].agent_id or
            deployment.checkpoint_id != CHECKPOINT or
            deployment.base_model_slug != MODEL or
            deployment.role != "test" or
            deployment.status != "DEPLOYED" or
            not deployment.test_model_slug):
        raise RuntimeError("Deployment differs from the pinned playable Qwen")
    return deployment


def run_one(client: Client, deployment: object, *, task_id: int,
            split: str) -> dict:
    _require_guard()
    state = load_pilot_state(task_id, split)
    session = ProbeSession(state)
    actor_tid = client.trajectories.create().tid
    actor_closed = False
    frozen_tid: str | None = None
    frozen_closed = False
    try:
        actor = DeploymentCalls(
            client, STEP49_DEPLOYMENT_ID, deployment.test_model_slug,
            actor_tid, actor=True)
        actor_move_start = time.perf_counter()
        messages = session.initial_messages()
        for _ in range(2):
            raw = actor.ask(messages).raw
            feedback = session.probe(raw)
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content":
                             session.next_user_message(feedback)})
        final_raw = actor.ask(messages).raw
        actor_move_elapsed_seconds = time.perf_counter() - actor_move_start
        frozen_tid = client.trajectories.create().tid
        frozen = DeploymentCalls(
            client, STEP49_DEPLOYMENT_ID, deployment.test_model_slug,
            frozen_tid, actor=False)
        result = session.finalize(final_raw, policy=frozen,
                                  grade_first_probe=True)
        result.update(task_id=task_id, split=split, scenario=state["scenario"],
                      protocol_id=PROTOCOL_ID,
                      actor_trajectory_id=actor_tid,
                      frozen_trajectory_id=frozen_tid,
                      actor_move_elapsed_seconds=round(
                          actor_move_elapsed_seconds, 3),
                      actor_usage=actor.metrics(),
                      frozen_usage=frozen.metrics())
        if result["final"]["termination_reason"] != "ENV_DONE":
            raise RuntimeError("Final decision lacks a completed local grade")
        if result["first_probe_counterfactual"]["termination_reason"] != "ENV_DONE":
            raise RuntimeError("First probe lacks a finished comparison grade")
        client.trajectories.complete(frozen_tid, termination_reason="ENV_DONE")
        frozen_closed = True
        client.trajectories.log_reward(
            actor_tid, name="decision_probe_v2_final",
            value=result["final"]["reward"],
            explanation=json.dumps({
                "state_sha256": result["state_sha256"],
                "first_event": result["final"]["first_event"],
                "first_probe_counterfactual_reward":
                    result["first_probe_counterfactual"]["reward"],
                "actor_usage": result["actor_usage"],
                "frozen_usage": result["frozen_usage"],
            }, separators=(",", ":")),
        )
        client.trajectories.complete(actor_tid, termination_reason="ENV_DONE")
        actor_closed = True
        return result
    except BaseException:
        if frozen_tid is not None and not frozen_closed:
            client.trajectories.complete(frozen_tid, termination_reason="ERROR")
        if not actor_closed:
            client.trajectories.complete(actor_tid, termination_reason="ERROR")
        raise


def summarize(cases: list[dict]) -> dict:
    if not cases:
        raise ValueError("At least one completed calibration case is required")
    first = [row["first_probe_counterfactual"]["reward"] for row in cases]
    final = [row["final"]["reward"] for row in cases]
    def p95(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3)

    actor_latencies = [value for row in cases
                       for value in row["actor_usage"]["latencies_seconds"]]
    frozen_latencies = [value for row in cases
                        for value in row["frozen_usage"]["latencies_seconds"]]
    by_state: dict[int, list[float]] = {}
    by_state_valid_actions: dict[int, dict[str, list[float]]] = {}
    for row in cases:
        by_state.setdefault(row["task_id"], []).append(row["final"]["reward"])
        action_hash = row["final_action_sha256"]
        if row["final"]["schema_valid"] and isinstance(action_hash, str):
            by_state_valid_actions.setdefault(row["task_id"], {}).setdefault(
                action_hash, []).append(row["final"]["reward"])
    valid_action_spans = {}
    for key, actions in by_state_valid_actions.items():
        action_means = [mean(values) for values in actions.values()]
        valid_action_spans[key] = (
            max(action_means) - min(action_means)
            if len(action_means) >= 2 else 0.0)
    return {
        "cases": len(cases),
        "final_valid": sum(row["final"]["schema_valid"] for row in cases),
        "final_env_done": sum(row["final"]["termination_reason"] == "ENV_DONE"
                              for row in cases),
        "first_probe_valid": sum(row["first_probe_counterfactual"]["schema_valid"]
                                 for row in cases),
        "mean_first_probe_reward": round(mean(first), 6),
        "mean_final_reward": round(mean(final), 6),
        "mean_final_minus_first": round(mean(f - p for f, p in zip(final, first)), 6),
        "per_state_final_reward_span": {
            str(key): round(max(values) - min(values), 6)
            for key, values in sorted(by_state.items())},
        "per_state_unique_valid_final_actions": {
            str(key): len(by_state_valid_actions.get(key, {}))
            for key in sorted(by_state)},
        "per_state_valid_action_reward_span": {
            str(key): round(valid_action_spans.get(key, 0.0), 6)
            for key in sorted(by_state)},
        "states_with_material_final_span_0_02": sum(
            span >= 0.02 for span in valid_action_spans.values()),
        "p95_actor_move_elapsed_seconds": p95([
            row["actor_move_elapsed_seconds"] for row in cases]),
        "p95_actor_call_latency_seconds": p95(actor_latencies),
        "p95_frozen_call_latency_seconds": p95(frozen_latencies),
        "actor_calls": sum(row["actor_usage"]["calls"] for row in cases),
        "frozen_calls": sum(row["frozen_usage"]["calls"] for row in cases),
        "reported_prompt_tokens": sum(
            row[usage]["prompt_tokens_when_reported"]
            for row in cases for usage in ("actor_usage", "frozen_usage")),
        "reported_completion_tokens": sum(
            row[usage]["completion_tokens_when_reported"]
            for row in cases for usage in ("actor_usage", "frozen_usage")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 8:
        parser.error("--repeats must be 1..8")
    _require_guard()
    client = Client()
    deployment = _verified_deployment(client)
    rows = [run_one(client, deployment, task_id=args.task_id,
                    split=args.split) for _ in range(args.repeats)]
    report = {"version": "decision-probe-v2-calibration",
              "protocol_id": PROTOCOL_ID,
              "deployment_id": STEP49_DEPLOYMENT_ID,
              "checkpoint_id": CHECKPOINT,
              "probe_count": 2,
              "managed_eval_native_grade": False,
              "grade_source": "local_guarded_v11_replay_with_pinned_step49",
              "calibration_only_first_probe_full_game_grade": True,
              "summary": summarize(rows), "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps({"report": str(args.output), "summary": report["summary"]},
                     separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"probe_worker_error": type(exc).__name__,
                          "message": str(exc)}, separators=(",", ":")),
              file=sys.stderr)
        raise
