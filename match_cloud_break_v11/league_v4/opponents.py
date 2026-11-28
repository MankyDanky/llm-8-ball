"""Fixed opponents for league training; neither calls the trainable policy."""

from __future__ import annotations

import json
from dataclasses import dataclass

from physics_v2.engine import TABLE, score
from physics_v3.planner import build_hints
from physics_v3.schema import parse_shot


@dataclass(frozen=True)
class Reply:
    raw: str
    finish_reason: str | None = None


class PhysicsSearchOpponent:
    """Deterministic, bounded lookahead over direct pots and a legal safety.

    The search policy samples a small set for speed. Its limited candidates do
    not restrict the trainable actor's continuous physical action space.
    """

    def __init__(self, max_simulations: int = 24):
        if max_simulations < 1:
            raise ValueError("max_simulations must be positive")
        self.max_simulations = max_simulations

    def __call__(self, task: dict, observation: str) -> Reply:
        del observation
        if task["phase"] == "break":
            payload = {
                "intent": "break", "angle_deg": 90.0, "power": 0.92,
                "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
                "cue_x": round(TABLE.w / 2, 5),
                "cue_y": round(TABLE.l * 0.19, 5),
            }
            return Reply(json.dumps(payload, separators=(",", ":")))

        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        hints = build_hints(task, limit=8)
        best: tuple[tuple[float, ...], dict] | None = None
        attempts = 0
        for hint in hints:
            # The hint is only a starting angle. In particular, the actor can
            # choose spin, elevation, placement and every other angle freely.
            distance = hint["cue_distance"] + hint["object_distance"]
            base_power = max(0.28, min(0.78, 0.23 + 0.13 * distance))
            for power in (base_power, min(0.90, base_power + 0.17)):
                for offset in (0.0, -1.2, 1.2):
                    if attempts >= self.max_simulations:
                        break
                    payload = {
                        "intent": "pot", "angle_deg": (hint["ghost_angle_deg"] + offset) % 360,
                        "power": power, "side_spin": 0.0, "top_spin": 0.0,
                        "elevation_deg": 0.0,
                        "call_ball": hint["ball"], "call_pocket": hint["pocket"],
                    }
                    if task["placement"] != "none":
                        payload["cue_x"] = hint.get("cue_x", cue["x"])
                        payload["cue_y"] = hint.get("cue_y", cue["y"])
                    try:
                        parsed = parse_shot(json.dumps(payload), task)
                    except ValueError:
                        # A rounded suggested ball-in-hand position can land
                        # just outside the legal collision margin. The cue's
                        # existing placement in a playable Game is valid.
                        if task["placement"] == "none":
                            continue
                        payload["cue_x"], payload["cue_y"] = cue["x"], cue["y"]
                        try:
                            parsed = parse_shot(json.dumps(payload), task)
                        except ValueError:
                            continue
                    _, details = score(task, parsed.action)
                    attempts += 1
                    # Real outcomes dominate a weak geometric tie-breaker.
                    rank = (
                        float(not details["foul"]),
                        float(details["called_pot"]),
                        float(details["first_hit"] == hint["ball"]),
                        float(len(set(details["pocketed"]) - {"cue", "8"})),
                        -float(hint["cut_deg"]),
                        -float(distance),
                    )
                    if best is None or rank > best[0]:
                        best = (rank, payload)
                    if details["called_pot"] and not details["foul"]:
                        return Reply(json.dumps(payload, separators=(",", ":")))
                if attempts >= self.max_simulations:
                    break
            if attempts >= self.max_simulations:
                break

        if best is not None:
            return Reply(json.dumps(best[1], separators=(",", ":")))
        # A reachable game always has at least one legal target, but keep a
        # deterministic fallback for unusual table layouts.
        raise RuntimeError("Physics opponent found no legal target")


class FrozenDeploymentOpponent:
    """Call a deployed checkpoint on its own trajectory and API client."""

    def __init__(self, deployment_id: str, api_key: str):
        if not deployment_id or not api_key:
            raise ValueError("A deployment ID and an API key are required")
        from trajectory import Client

        self.client = Client(api_key=api_key)
        self.deployment_id = deployment_id
        deployment = self.client.deployments.retrieve(deployment_id)
        if deployment.status != "DEPLOYED":
            raise RuntimeError(f"Opponent deployment {deployment_id} is not ready")
        self.model_slug = deployment.test_model_slug
        self.tid = self.client.trajectories.create().tid
        self.closed = False

    def __call__(self, task: dict, observation: str) -> Reply:
        from physics_v3.prompt import SYSTEM_PROMPT

        completion = self.client.deployments.create_chat_completion(
            self.deployment_id,
            model=self.model_slug,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": observation},
            ],
            x_trajectory_id=self.tid,
            disable_thinking=True,
            temperature=0.0,
            top_p=1.0,
            max_tokens=4096,
        )
        choice = completion.choices[0]
        return Reply(choice.message.content or "", choice.finish_reason)

    def close(self, *, success: bool) -> None:
        if not self.closed:
            self.client.trajectories.complete(
                self.tid, termination_reason="ENV_DONE" if success else "ERROR")
            self.closed = True
