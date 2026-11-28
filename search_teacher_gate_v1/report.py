"""Strict native-game and paired-rack audit for Qwen versus guarded search."""

from __future__ import annotations

import random
from collections import Counter

from search_teacher_gate_v1.openings import (KINDS, RACKS_PER_KIND,
                                             identities, verify_openings)


MAX_SHOTS = 80
EXPECTED = {(kind, seed, seat) for kind, seed in identities()
            for seat in (0, 1)}


def _count(value: object, name: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _interval(values: list[float], seed: int) -> list[float]:
    if not values:
        raise ValueError("No complete paired racks")
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                     for _ in range(5_000))
    return [round(samples[125], 4), round(samples[4874], 4)]


def summarize_matches(rows: list[tuple[float, dict]]) -> dict:
    openings = verify_openings()
    seen: dict[tuple[str, int, int], tuple[float, dict]] = {}
    for reward, row in rows:
        if not isinstance(row, dict):
            raise ValueError("A game summary is missing")
        key = row.get("kind"), row.get("seed"), row.get("qwen_seat")
        if key not in EXPECTED or key in seen:
            raise ValueError(f"Unexpected or duplicate game {key}")
        kind, seed, seat = key
        opening = openings[kind, seed]
        if (row.get("opening") != opening["opening"] or
                row.get("opening_sha256") != opening["state_sha256"] or
                row.get("geometry_sha256") != opening["geometry_sha256"] or
                row.get("search_simulations") != 24):
            raise ValueError(f"Opening or search budget mismatch for {key}")
        winner = row.get("winner")
        if winner not in (0, 1, None) or isinstance(winner, bool):
            raise ValueError(f"Invalid winner for {key}")
        if reward not in (0.0, 0.5, 1.0) or \
                reward != (float(winner == seat) if winner is not None else 0.5):
            raise ValueError(f"Native reward and winner disagree for {key}")
        ending = row.get("ending")
        if ending not in ("eight_ball", "invalid_qwen_shot", "shot_limit"):
            raise ValueError(f"Invalid game ending for {key}")
        shots = _count(row.get("shots"), "shots", MAX_SHOTS)
        if (ending == "shot_limit") != (winner is None):
            raise ValueError(f"Winner/shot-limit contradiction for {key}")
        if ending == "shot_limit" and shots != MAX_SHOTS:
            raise ValueError(f"Early shot-limit draw for {key}")
        invalid = row.get("invalid")
        if ending == "invalid_qwen_shot":
            if (winner != 1 - seat or not isinstance(invalid, str) or not invalid):
                raise ValueError(f"Invalid Qwen forfeit summary for {key}")
        elif invalid is not None:
            raise ValueError(f"Unwarranted parser error for {key}")
        if shots:
            if (row.get("first_shot_phase") !=
                    ("regular" if kind == "post" else "break") or
                    row.get("first_shooter") != 0):
                raise ValueError(f"Wrong first played shot for {key}")
        elif (ending != "invalid_qwen_shot" or seat != 0 or
              row.get("first_shot_phase") is not None or
              row.get("first_shooter") is not None):
            raise ValueError(f"Unplayed game was not an immediate Qwen forfeit for {key}")
        if kind == "break" and shots:
            pocketed = row.get("break_pocketed")
            if (not isinstance(pocketed, list) or len(pocketed) != len(set(pocketed)) or
                    type(row.get("break_foul")) is not bool or
                    row.get("break_winner_after") not in (0, 1, None) or
                    ("8" in pocketed) != (row["break_winner_after"] is not None)):
                raise ValueError(f"Malformed played break for {key}")
            if "8" in pocketed and row["break_winner_after"] != \
                    (1 if row["break_foul"] else 0):
                raise ValueError(f"Incorrect 8-on-break winner for {key}")
        elif (row.get("break_pocketed") != [] or row.get("break_foul") is not None or
              row.get("break_winner_after") is not None):
            raise ValueError(f"Post-break game or unplayed break has a break event for {key}")
        terminal = row.get("terminal_shot")
        if ending == "eight_ball":
            if (not isinstance(terminal, dict) or
                    terminal.get("player") not in (0, 1) or
                    type(terminal.get("foul")) is not bool or
                    type(terminal.get("scratch")) is not bool or
                    type(terminal.get("early_eight")) is not bool or
                    type(terminal.get("called_eight")) is not bool or
                    terminal.get("phase_before") not in ("regular", "break") or
                    "8" not in terminal.get("pocketed", [])):
                raise ValueError(f"Malformed terminal 8-ball shot for {key}")
            if winner != (1 - terminal["player"] if terminal["foul"]
                          else terminal["player"]):
                raise ValueError(f"Eight-ball foul/winner contradiction for {key}")
            if terminal["phase_before"] == "break" and \
                    (kind != "break" or shots != 1):
                raise ValueError(f"Unexpected 8 on break for {key}")
            if terminal["early_eight"] and not terminal["foul"]:
                raise ValueError(f"Early 8 was marked legal for {key}")
        elif terminal is not None:
            raise ValueError(f"Non-8 ending carried a terminal 8 event for {key}")
        if row.get("groups") not in (["open", "open"], ["solids", "stripes"],
                                     ["stripes", "solids"]):
            raise ValueError(f"Invalid assigned groups for {key}")
        for name in ("qwen_fouls", "search_fouls", "qwen_called_pots",
                     "search_called_pots"):
            _count(row.get(name), name, shots)
        calls = _count(row.get("qwen_calls"), "Qwen calls", shots + 1)
        if calls == 0 and ending == "invalid_qwen_shot":
            raise ValueError(f"A Qwen forfeit has no model call for {key}")
        _count(row.get("qwen_prompt_tokens_reported"), "prompt tokens", 10_000_000)
        _count(row.get("qwen_completion_tokens_reported"), "completion tokens", 10_000_000)
        seen[key] = (float(reward), row)

    if set(seen) != EXPECTED or len(rows) != len(EXPECTED):
        raise ValueError(f"Missing or repeated games: {len(EXPECTED) - len(seen)}")

    cohorts = {}
    for kind in KINDS:
        pairs = [(seen[kind, seed, 0][0] + seen[kind, seed, 1][0]) / 2
                 for this_kind, seed in identities() if this_kind == kind]
        games = [seen[kind, seed, seat] for this_kind, seed in identities()
                 if this_kind == kind for seat in (0, 1)]
        rewards = [value for value, _ in games]
        summaries = [row for _, row in games]
        cohorts[kind] = {
            "racks": RACKS_PER_KIND, "games": len(games),
            "qwen_wins": rewards.count(1.0),
            "search_wins": rewards.count(0.0),
            "draws": rewards.count(0.5),
            "search_match_score": round(1 - sum(rewards) / len(rewards), 4),
            "search_paired_rack_bootstrap_95_percent_interval":
                [round(1 - v, 4) for v in _interval(pairs, 20261126 + KINDS.index(kind))[::-1]],
            "by_qwen_seat": {
                str(seat): {
                    "qwen_wins": sum(seen[kind, seed, seat][0] == 1
                                    for this_kind, seed in identities() if this_kind == kind),
                    "search_wins": sum(seen[kind, seed, seat][0] == 0
                                      for this_kind, seed in identities() if this_kind == kind),
                    "draws": sum(seen[kind, seed, seat][0] == 0.5
                                 for this_kind, seed in identities() if this_kind == kind),
                } for seat in (0, 1)},
            "endings": dict(Counter(row["ending"] for row in summaries)),
            "qwen_fouls": sum(row["qwen_fouls"] for row in summaries),
            "search_fouls": sum(row["search_fouls"] for row in summaries),
            "qwen_called_pots": sum(row["qwen_called_pots"] for row in summaries),
            "search_called_pots": sum(row["search_called_pots"] for row in summaries),
            "qwen_calls": sum(row["qwen_calls"] for row in summaries),
            "qwen_prompt_tokens_reported": sum(row["qwen_prompt_tokens_reported"]
                                               for row in summaries),
            "qwen_completion_tokens_reported": sum(row["qwen_completion_tokens_reported"]
                                                   for row in summaries),
            "one_shot_games": sum(row["shots"] == 1 for row in summaries),
        }
    all_pairs = [(seen[kind, seed, 0][0] + seen[kind, seed, 1][0]) / 2
                 for kind, seed in identities()]
    all_rewards = [value for value, _ in seen.values()]
    combined_interval = _interval(all_pairs, 20261128)
    result = {
        "games": len(EXPECTED), "racks": len(identities()),
        "qwen_wins": all_rewards.count(1.0),
        "search_wins": all_rewards.count(0.0),
        "draws": all_rewards.count(0.5),
        "search_match_score": round(1 - sum(all_rewards) / len(all_rewards), 4),
        "search_paired_rack_bootstrap_95_percent_interval":
            [round(1 - v, 4) for v in combined_interval[::-1]],
        "cohorts": cohorts,
    }
    invalid_qwen = sum(cohort["endings"].get("invalid_qwen_shot", 0)
                       for cohort in cohorts.values())
    one_shot = sum(cohort["one_shot_games"] for cohort in cohorts.values())
    seat_scores = {
        str(seat): round(sum(cohort["by_qwen_seat"][str(seat)]["search_wins"] +
                             0.5 * cohort["by_qwen_seat"][str(seat)]["draws"]
                             for cohort in cohorts.values()) /
                         (RACKS_PER_KIND * len(KINDS)), 4)
        for seat in (0, 1)
    }
    criteria = {
        "both_cohort_scores_above_half":
            all(cohort["search_match_score"] > 0.5 for cohort in cohorts.values()),
        "both_cohort_paired_lower_bounds_above_half":
            all(cohort["search_paired_rack_bootstrap_95_percent_interval"][0] > 0.5
                for cohort in cohorts.values()),
        "both_qwen_seat_search_scores_above_half":
            all(score > 0.5 for score in seat_scores.values()),
        "at_most_five_invalid_qwen_shots": invalid_qwen <= 5,
        "at_most_five_one_shot_games": one_shot <= 5,
    }
    result["teacher_gate"] = {
        "passed": all(criteria.values()), "criteria": criteria,
        "invalid_qwen_shots": invalid_qwen,
        "one_shot_games": one_shot,
        "search_match_score_by_qwen_seat": seat_scores,
    }
    return result
