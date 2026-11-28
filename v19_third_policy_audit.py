"""Offline, one-pair-per-table holdout audit of the revised dual reward.

The source is the 1,608-shot v18 native screen.  Only disjoint development
tables are used here; their shots never qualify training repeats.  Pair
selection is fixed by the *old* native reward before any third-policy outcome
is computed.  The third policy ranks physical successor quality and does not
participate in the v19 reward.  This is a local counterfactual audit, not a
new native Trajectory v19 evaluation or a full-game skill test.
"""

from __future__ import annotations

import json
import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

from decision_v10.harness import _play_parsed, continue_game, game_from_state
from diverse_collection_v18_signal.report import signal_summary
from diverse_collection_v19_train.reward import (ALTERNATE_WEIGHT,
                                                PRIMARY_WEIGHT,
                                                TACTICAL_WEIGHT)
from diverse_collection_v5.selection import selected_state
from physics_v2.engine import TABLE
from physics_v3.schema import parse_shot
from physics_v7.planner import build_hints
from physics_v8.guard import PhysicsStateError, score as guarded_score


ROOT = Path(__file__).resolve().parent
PROFILE = "pilot-v14-4096"
OFFLINE = ROOT / f".trajectory-v18-signal-full1608-{PROFILE}-offline-state.json"
NATIVE = ROOT / f".trajectory-v18-full1608-{PROFILE}-native.jsonl"
PAID = ROOT / f".trajectory-v18-full1608-{PROFILE}-paid-state.json"
REPORT = ROOT / "v19_third_policy_audit_report.json"
ALT8 = ROOT / "v19_alt8_outcomes.json"
MATERIAL_SPREAD = .02
THIRD_CANDIDATES = 6
MIN_MATERIAL_PAIRS = 16
MIN_DECISIVE_PAIRS = 12
MIN_DECISIVE_SCENARIOS = 6
MAX_REVERSAL_FRACTION = .20


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


class PositionScoreOpponent:
    """Choose the best guarded one-step score, including cue position.

    The reward's two policies return the first clean called pot in a direct-
    pot search.  This policy ranks all tried successors by a continuous
    physical score.  It shares the pool physics and hint geometry, so it is
    an independent decision rule, not an independent physics simulator.
    """

    def __init__(self, candidates: int = THIRD_CANDIDATES):
        require(type(candidates) is int and candidates >= 6,
                "Third-policy candidate count is invalid")
        self.candidates = candidates

    def __call__(self, task: dict, observation: str = "") -> str:
        del observation
        if task["phase"] == "break":
            return json.dumps({
                "intent": "break", "angle_deg": 90.0, "power": .92,
                "side_spin": 0.0, "top_spin": 0.0, "elevation_deg": 0.0,
                "cue_x": round(TABLE.w / 2, 5),
                "cue_y": round(TABLE.l * .19, 5),
            }, separators=(",", ":"))
        cue = next(ball for ball in task["balls"] if ball["id"] == "cue")
        best: tuple[tuple, dict] | None = None
        tries = 0
        for hint in build_hints(task, limit=8):
            distance = hint["cue_distance"] + hint["object_distance"]
            base_power = max(.28, min(.78, .23 + .13 * distance))
            for power in (base_power, min(.90, base_power + .17)):
                for offset in (0.0, -1.2, 1.2):
                    if tries >= self.candidates:
                        break
                    payload = {
                        "intent": "pot", "angle_deg":
                        (hint["ghost_angle_deg"] + offset) % 360,
                        "power": power, "side_spin": 0.0,
                        "top_spin": 0.0, "elevation_deg": 0.0,
                        "call_ball": hint["ball"], "call_pocket": hint["pocket"],
                    }
                    if task["placement"] != "none":
                        payload["cue_x"] = hint.get("cue_x", cue["x"])
                        payload["cue_y"] = hint.get("cue_y", cue["y"])
                    try:
                        parsed = parse_shot(json.dumps(payload), task)
                    except ValueError:
                        if task["placement"] == "none":
                            continue
                        payload["cue_x"], payload["cue_y"] = cue["x"], cue["y"]
                        try:
                            parsed = parse_shot(json.dumps(payload), task)
                        except ValueError:
                            continue
                    try:
                        quality, details = guarded_score(task, parsed.action)
                    except PhysicsStateError:
                        continue
                    tries += 1
                    rank = (not details["foul"], quality,
                            details["called_pot"],
                            len(set(details["pocketed"]) - {"cue", "8"}),
                            -hint["cut_deg"], -distance)
                    if best is None or rank > best[0]:
                        best = (rank, payload)
                if tries >= self.candidates:
                    break
            if tries >= self.candidates:
                break
        require(best is not None, "Position policy found no physical candidate")
        return json.dumps(best[1], separators=(",", ":"))


def select_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """One deterministic maximum old-reward-spread pair per dev table."""
    grouped = defaultdict(list)
    for row in rows:
        if row["split"] == "test" and row["schema_valid"] and \
                not row["first_shot_foul"] and row["action"] is not None:
            grouped[(row["source"], row["source_task_id"],
                     row["state_sha256"], row["prompt_sha256"])].append(row)
    selected = []
    for _key, group in sorted(grouped.items()):
        pairs = [(a, b) for a, b in combinations(
            sorted(group, key=lambda r: r["trajectory_id"]), 2)
            if a["action"] != b["action"] and
            abs(a["reward"] - b["reward"]) >= MATERIAL_SPREAD]
        if pairs:
            selected.append(min(pairs, key=lambda pair: (
                -abs(pair[0]["reward"] - pair[1]["reward"]),
                pair[0]["trajectory_id"], pair[1]["trajectory_id"])))
    return selected


def third_outcome(state: dict, action: dict, first_event: dict) -> dict:
    game = game_from_state(state)
    parsed = parse_shot(json.dumps(action, separators=(",", ":")), game.task())
    first = _play_parsed(game, parsed)
    require(json.loads(json.dumps(first, sort_keys=True)) == first_event and
            not first["foul"],
            "Third-policy first event differs from native physical replay")
    if game.winner is None:
        winner, shots = continue_game(
            game, policy=PositionScoreOpponent(), max_followup_shots=40)
    else:
        winner, shots = game.winner, 0
    require(winner in (0, 1), "Third-policy continuation did not finish")
    return {"winner": winner, "actor_win": winner == state["turn"],
            "followup_shots": shots}


def _third_job(job: tuple[dict, dict, dict]) -> dict:
    return third_outcome(*job)


def audit() -> dict:
    require(OFFLINE.is_file() and NATIVE.is_file() and PAID.is_file() and
            ALT8.is_file(),
            "Pinned v18 native source files are missing")
    offline, paid = json.loads(OFFLINE.read_text()), json.loads(PAID.read_text())
    alternate = json.loads(ALT8.read_text())
    native_sha = hashlib.sha256(NATIVE.read_bytes()).hexdigest()
    offline_sha = hashlib.sha256(OFFLINE.read_bytes()).hexdigest()
    require(paid.get("eval_id") == "evr_3b45c559a3d54d13a949568976b1ce94" and
            paid.get("profile") == PROFILE and
            offline.get("profile") == PROFILE and
            len(offline.get("rows", {})) == 1608 and
            alternate.get("source_eval_id") == paid["eval_id"] and
            alternate.get("profile") == PROFILE and
            alternate.get("native_export_sha256") == native_sha and
            alternate.get("offline_state_sha256") == offline_sha and
            len(alternate.get("outcomes_by_trajectory_id", {})) == 1608,
            "Pinned v18 source identity changed")
    strict = list(offline["rows"].values())
    signal_summary(strict, "full1608", PROFILE)
    pairs = select_pairs(strict)
    require(len(pairs) >= MIN_MATERIAL_PAIRS,
            "Too few distinct dev states with material source reward variation")
    needed = {arm["trajectory_id"] for pair in pairs for arm in pair}
    native = {}
    for line in NATIVE.read_text().splitlines():
        record = json.loads(line)
        tid = record["trajectory_id"]
        if tid in needed:
            require(tid not in native, "Duplicate selected native trajectory")
            native[tid] = record
    require(set(native) == needed,
            "Native export lacks selected development trajectories")
    result_rows = []
    dual_cache = {}
    third_jobs = {}
    for a, b in pairs:
        key = (a["source"], a["source_task_id"])
        state = selected_state(key[0], key[1], "test")
        require(a["state_sha256"] == b["state_sha256"] ==
                state["state_sha256"] and
                a["prompt_sha256"] == b["prompt_sha256"],
                "Holdout pair mixes physical tables or prompts")
        arms = []
        for row in (a, b):
            tid = row["trajectory_id"]
            record_sha = hashlib.sha256(json.dumps(
                native[tid], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            require(offline["record_sha256_by_id"].get(tid) == record_sha,
                    "Selected native row differs from prior strict replay")
            if tid not in dual_cache:
                grade = json.loads(native[tid]["reward_explanation"])
                require(grade["reward"] == row["reward"] and
                        grade["winner"] == row["winner"],
                        "Native reward explanation differs from strict replay")
                alt = alternate["outcomes_by_trajectory_id"][tid]
                if grade["kind"] == "continued_game":
                    require(alt is not None and alt["alternate_winner"] in (0, 1) and
                            alt["alternate_outcome"] in (0, 1),
                            "Alternate policy outcome is missing")
                    dual_reward = round(
                        PRIMARY_WEIGHT * grade["continuation_outcome"] +
                        ALTERNATE_WEIGHT * alt["alternate_outcome"] +
                        TACTICAL_WEIGHT * grade["tactical_reward"], 6)
                else:
                    require(alt is None and grade["kind"] == "first_shot_win",
                            "Unexpected first-shot terminal in clean pair")
                    dual_reward = grade["reward"]
                dual_cache[tid] = {"reward": dual_reward,
                                   "primary_winner": grade["winner"],
                                   "alternate_winner":
                                       alt["alternate_winner"] if alt else None,
                                   "first_event": grade["first_event"]}
                third_jobs[tid] = (state, row["action"], grade["first_event"])
            dual = dual_cache[tid]
            arms.append({"trajectory_id": tid, "source_reward": row["reward"],
                         "dual_reward": dual["reward"],
                         "primary_winner": dual["primary_winner"],
                         "alternate_winner": dual["alternate_winner"]})
        result_rows.append({"source": key[0], "source_task_id": key[1],
                            "scenario": a["scenario"],
                            "state_sha256": state["state_sha256"],
                            "prompt_sha256": a["prompt_sha256"],
                            "source_reward_spread": round(
                                abs(a["reward"] - b["reward"]), 6),
                            "arms": arms})
    task_ids = sorted(third_jobs)
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                             mp_context=get_context("spawn")) as pool:
        third_cache = dict(zip(task_ids, pool.map(
            _third_job, (third_jobs[tid] for tid in task_ids), chunksize=1)))
    for result in result_rows:
        arms = result["arms"]
        for arm in arms:
            arm["third"] = third_cache[arm["trajectory_id"]]
        dual_gap = abs(arms[0]["dual_reward"] - arms[1]["dual_reward"])
        third_different = (arms[0]["third"]["actor_win"] !=
                           arms[1]["third"]["actor_win"])
        if dual_gap < MATERIAL_SPREAD:
            ordering = "dual_not_material"
        elif not third_different:
            ordering = "third_same_winner"
        elif (arms[0]["dual_reward"] > arms[1]["dual_reward"]) == \
                arms[0]["third"]["actor_win"]:
            ordering = "agrees"
        else:
            ordering = "reverses"
        result["dual_reward_spread"] = round(dual_gap, 6)
        result["ordering"] = ordering
    counts = Counter(row["ordering"] for row in result_rows)
    decisive = counts["agrees"] + counts["reverses"]
    scenarios = {row["scenario"] for row in result_rows
                 if row["ordering"] in {"agrees", "reverses"}}
    reversal_fraction = (counts["reverses"] / decisive if decisive else None)
    gates = {
        "material_dual_reward_at_least_16_dev_states":
            len(result_rows) - counts["dual_not_material"] >= MIN_MATERIAL_PAIRS,
        "third_policy_decisive_at_least_12_dev_states":
            decisive >= MIN_DECISIVE_PAIRS,
        "third_policy_decisive_at_least_six_scenarios":
            len(scenarios) >= MIN_DECISIVE_SCENARIOS,
        "third_policy_reversals_at_most_20pct":
            decisive > 0 and counts["reverses"] <=
            int(MAX_REVERSAL_FRACTION * decisive),
    }
    return {"version": "v19-third-position-policy-holdout-v1",
            "source_eval_id": paid["eval_id"], "profile": PROFILE,
            "source_native_export_sha256": native_sha,
            "source_offline_state_sha256": offline_sha,
            "source_paid_receipt_sha256": hashlib.sha256(PAID.read_bytes()).hexdigest(),
            "source_alt8_counterfactual_sha256": hashlib.sha256(ALT8.read_bytes()).hexdigest(),
            "source_native_rollouts": 1608,
            "selected_dev_state_pairs": len(result_rows),
            "unique_dev_state_pairs": len({(r["source"], r["source_task_id"])
                                           for r in result_rows}),
            "pair_selection": "one max native-v18 reward gap per disjoint dev table",
            "minimum_source_pair_spread": MATERIAL_SPREAD,
            "third_policy": "guarded physics_v7 hints ranked by continuous physical successor score",
            "third_policy_candidates": THIRD_CANDIDATES,
            "third_policy_in_v19_reward": False,
            "counts": dict(counts), "decisive_scenarios": sorted(scenarios),
            "reversal_fraction": (round(reversal_fraction, 6)
                                  if reversal_fraction is not None else None),
            "gates": gates, "third_policy_gate_pass": all(gates.values()),
            "limitations": [
                "This is an offline counterfactual on previously sampled model actions, not a native v19 reward run.",
                "The third policy uses the same pool simulator and related direct-pot hint geometry.",
                "Each development table contributes at most one pair; the source model is unchanged.",
                "This audit does not establish improvement in complete human-versus-model games.",
            ],
            "rows": result_rows}


def main() -> None:
    result = audit()
    REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
