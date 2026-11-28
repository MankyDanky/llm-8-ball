"""Approximate foul-cause audit from managed full-game actor turns.

The benchmark reward stores per-game foul and pot counts, not per-shot causes.
This tool reconstructs each actor's shot from the four-decimal ball positions
shown in its prompt and reruns the local Pooltool scorer. Compare its per-game
counts to the native reward before relying on a foul-cause estimate; rounding
can change a very close collision.

Usage: uv run python league_shot_audit.py evr_... --spec-version v4|v5
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from trajectory import Client

from league_v4_report import read_run
from league_v5.spec import SPEC_NAME as V5_SPEC_NAME
from physics_v2.engine import legal_targets, score, simulate
from physics_v3.planner import build_hints as v4_hints
from physics_v3.schema import parse_shot
from physics_v5.planner import build_hints as v5_hints


STATE = re.compile(r"^Phase=(\w+); your group=(\w+); cue placement=(\w+);", re.M)
BALLS = re.compile(r"^Balls(?: \(cue first, then numeric ID\))?: (.*)$", re.M)
BALL = re.compile(r"\b(cue|\d+)=\((-?[\d.]+),(-?[\d.]+)\)")


def prompt_task(prompt: str) -> dict:
    state = STATE.search(prompt)
    balls = BALLS.search(prompt)
    if state is None or balls is None:
        raise ValueError("Shot prompt lacks the expected state or balls line")
    return {
        "id": 0, "phase": state.group(1), "group": state.group(2),
        "placement": state.group(3),
        "balls": [{"id": ball_id, "x": float(x), "y": float(y)}
                  for ball_id, x, y in BALL.findall(balls.group(1))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--spec-version", choices=("v4", "v5"), required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    client = Client()
    kwargs = ({"spec_name": V5_SPEC_NAME, "task_namespace": "league_v5"}
              if args.spec_version == "v5" else {})
    run = read_run(client, args.run_id, workers=args.workers,
                   bootstrap_samples=100, **kwargs)
    identities = sorted(run.rows)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        step_lists = list(executor.map(
            lambda identity: list(client.trajectories.steps.list(
                run.rows[identity]["trajectory_id"], include_decisions=True,
                limit=200)), identities))
    overall = Counter()
    mismatches = []
    errors = []
    blocked_examples = []
    for identity, steps in zip(identities, step_lists):
        row = run.rows[identity]
        actual = Counter()
        for step in steps:
            try:
                prompt = [m.content for m in step.messages if m.role == "user"][-1]
                answer = [m.content for m in step.messages if m.role == "assistant"][-1]
                task = prompt_task(prompt)
                shot = parse_shot(answer, task)
                _, details = score(task, shot.action, simulate(task, shot.action))
            except (ValueError, IndexError, TypeError, KeyError) as exc:
                actual["invalid_action"] += 1
                errors.append({"identity": identity, "step": step.step_index,
                               "error": str(exc)})
                continue
            actual["shots"] += 1
            actual["foul"] += int(details["foul"])
            actual["called_pot"] += int(details["called_pot"])
            hints = (v5_hints(task, limit=6) if args.spec_version == "v5"
                     else v4_hints(task, limit=12))
            followed = next((hint for hint in hints
                             if hint["ball"] == shot.action.call_ball and
                             hint["pocket"] == shot.action.call_pocket and
                             abs((shot.action.angle_deg - hint["ghost_angle_deg"] +
                                  180) % 360 - 180) <= 0.03 and
                             ("cue_x" not in hint or
                              (shot.action.cue_x is not None and
                               shot.action.cue_y is not None and
                               abs(shot.action.cue_x - hint["cue_x"]) <= 0.0001 and
                               abs(shot.action.cue_y - hint["cue_y"]) <= 0.0001))), None)
            if followed:
                actual["followed_hint"] += 1
                actual["followed_hint_foul"] += int(details["foul"])
                if not followed["cue_lane_clear"]:
                    actual["followed_blocked_cue_hint"] += 1
                    actual["followed_blocked_cue_hint_foul"] += int(details["foul"])
                    if details["foul"] and len(blocked_examples) < 8:
                        blocked_examples.append({
                            "identity": identity, "step": step.step_index,
                            "call_ball": shot.action.call_ball,
                            "call_pocket": shot.action.call_pocket,
                            "angle_deg": shot.action.angle_deg,
                            "cue_blockers": followed["cue_blockers"],
                            "legal_first_contacts": sorted(legal_targets(task), key=int),
                            "actual_first_hit": details["first_hit"],
                            "scratched": details["scratch"],
                        })
                if not followed["object_lane_clear"]:
                    actual["followed_blocked_object_hint"] += 1
                    actual["followed_blocked_object_hint_foul"] += int(details["foul"])
            if details["foul"]:
                legal = legal_targets(task)
                pocketed = set(details["pocketed"])
                causes = {
                    "wrong_first": details["first_hit"] not in legal,
                    "wrong_ball_first": (details["first_hit"] is not None and
                                         details["first_hit"] not in legal),
                    "missed_all_balls": details["first_hit"] is None,
                    "scratch": details["scratch"],
                    "early_eight": "8" in pocketed and "8" not in legal,
                    "no_rail_or_pot": (not details["rail_after_contact"] and
                                       not pocketed - {"cue"}),
                    "uncalled_eight_pocket": ("8" in pocketed and
                                               ("8", shot.action.call_pocket) not in
                                               details["pocket_events"]),
                }
                for cause, present in causes.items():
                    actual[cause] += int(present)
        overall.update(actual)
        expected = (row["actor_shots"], row["actor_fouls"],
                    row["actor_called_pots"])
        reconstructed = (actual["shots"], actual["foul"], actual["called_pot"])
        if expected != reconstructed:
            mismatches.append({"identity": identity, "native": expected,
                               "reconstructed": reconstructed})
    print(json.dumps({
        "run_id": args.run_id, "spec_version": args.spec_version,
        "native_actor_shots": run.summary["shot_counts"]["actor"],
        "native_actor_fouls": run.summary["fouls"]["actor"],
        "native_actor_called_pots": run.summary["called_pots"]["actor"],
        "reconstructed": dict(overall),
        "games_with_count_mismatch": len(mismatches),
        "mismatches": mismatches, "parse_or_simulation_errors": errors,
        "blocked_hint_foul_examples": blocked_examples,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
