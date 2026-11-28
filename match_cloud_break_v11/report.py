"""Strict paired native-outcome audit for direct varied-break AI matches."""

from __future__ import annotations

import random
from collections import Counter

from match_cloud_break_v11.openings import (OPENING_KIND, RACKS, SEED_BASE,
                                             verify_openings)


MAX_SHOTS = 80
ENDINGS = {"eight_ball", "invalid_actor_shot", "invalid_qwen_shot", "shot_limit"}


def _count(value: object, label: str, upper: int) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def summarize_matches(rows: list[tuple[float, dict]]) -> dict:
    """Reject nonnative-looking, unpaired, nonbreak, or contradictory outcomes."""
    openings = verify_openings()
    expected = {(seed, seat) for seed in range(SEED_BASE, SEED_BASE + RACKS)
                for seat in (0, 1)}
    seen: dict[tuple[int, int], tuple[float, dict]] = {}
    endings: Counter[str] = Counter()
    eight: Counter[str] = Counter()
    break_eight: Counter[str] = Counter()
    for reward, summary in rows:
        if not isinstance(summary, dict):
            raise ValueError("Match summary must be an object")
        identity = summary.get("seed"), summary.get("actor_seat")
        if identity not in expected or identity in seen:
            raise ValueError(f"Unexpected or repeated match identity {identity}")
        seed, seat = identity
        opening = openings[seed]
        if (summary.get("opening") != OPENING_KIND or
                summary.get("rack_sha256") != opening["state_sha256"] or
                summary.get("rack_geometry_sha256") != opening["geometry_sha256"] or
                summary.get("rack_parameters") != opening["rack_parameters"]):
            raise ValueError(f"Wrong seed, state, or physical rack geometry for {identity}")
        if summary.get("first_attempt_phase") != "break":
            raise ValueError(f"Match {identity} did not offer the break first")
        if type(reward) not in (int, float) or reward not in (0.0, 0.5, 1.0):
            raise ValueError(f"Invalid native match reward for {identity}")
        winner = summary.get("winner")
        if winner not in (0, 1, None) or isinstance(winner, bool):
            raise ValueError(f"Invalid winner for {identity}")
        if reward != (0.5 if winner is None else float(winner == seat)):
            raise ValueError(f"Winner disagrees with native reward for {identity}")
        ending = summary.get("ending")
        if ending not in ENDINGS:
            raise ValueError(f"Invalid ending for {identity}")
        shots = _count(summary.get("shots"), "shots", MAX_SHOTS)
        if (ending == "shot_limit") != (winner is None):
            raise ValueError(f"Ending/winner contradiction for {identity}")
        if ending == "shot_limit" and shots != MAX_SHOTS:
            raise ValueError(f"Shot limit was not reached for {identity}")
        invalid = summary.get("invalid")
        if ending.startswith("invalid_"):
            if not isinstance(invalid, str) or not invalid:
                raise ValueError(f"Invalid-shot finish lacks parser error for {identity}")
            if winner != (1 - seat if ending == "invalid_actor_shot" else seat):
                raise ValueError(f"Invalid-shot winner contradiction for {identity}")
        elif invalid is not None:
            raise ValueError(f"Noninvalid match carries a parser error for {identity}")
        if shots:
            if (summary.get("first_shot_phase") != "break" or
                    summary.get("break_shooter") != 0 or
                    type(summary.get("break_foul")) is not bool or
                    summary.get("break_winner_after") not in (0, 1, None)):
                raise ValueError(f"No legal first break transition recorded for {identity}")
            potted = summary.get("break_pocketed")
            if (not isinstance(potted, list) or len(potted) != len(set(potted)) or
                    any(not isinstance(ball, str) or ball not in
                        ({"cue"} | {str(i) for i in range(1, 16)}) for ball in potted)):
                raise ValueError(f"Malformed break pocket list for {identity}")
            if ("8" in potted) != (summary["break_winner_after"] is not None):
                raise ValueError(f"Break 8/first winner contradiction for {identity}")
            if "8" in potted:
                expected_break_winner = 1 if summary["break_foul"] else 0
                if summary["break_winner_after"] != expected_break_winner:
                    raise ValueError(f"Wrong 8-on-break winner for {identity}")
                break_eight[("foul" if summary["break_foul"] else "legal") +
                            ("_actor" if seat == 0 else "_qwen")] += 1
            elif summary["break_winner_after"] is not None:
                raise ValueError(f"Unexpected break winner for {identity}")
        elif (ending not in {"invalid_actor_shot", "invalid_qwen_shot"} or
              summary.get("first_shot_phase") is not None or
              summary.get("break_shooter") is not None or
              summary.get("break_pocketed") != [] or
              summary.get("break_foul") is not None or
              summary.get("break_winner_after") is not None):
            raise ValueError(f"Unplayed match has a break event for {identity}")
        terminal = summary.get("terminal_shot")
        if ending == "eight_ball":
            if (not isinstance(terminal, dict) or
                    terminal.get("player") not in (0, 1) or
                    type(terminal.get("foul")) is not bool or
                    type(terminal.get("scratch")) is not bool or
                    type(terminal.get("early_eight")) is not bool or
                    type(terminal.get("called_eight")) is not bool or
                    terminal.get("phase_before") not in ("break", "regular") or
                    not isinstance(terminal.get("pocketed"), list) or
                    "8" not in terminal["pocketed"]):
                raise ValueError(f"Malformed terminal 8-ball event for {identity}")
            if winner != (1 - terminal["player"] if terminal["foul"]
                          else terminal["player"]):
                raise ValueError(f"Eight-ball foul/winner contradiction for {identity}")
            if (shots == 1) != (terminal["phase_before"] == "break"):
                raise ValueError(f"8-on-break shot/phase contradiction for {identity}")
            if terminal["phase_before"] == "break":
                if (terminal["player"] != 0 or terminal["early_eight"] or
                        terminal["called_eight"] or "8" not in summary["break_pocketed"] or
                        terminal["foul"] != summary["break_foul"]):
                    raise ValueError(f"Break 8 details disagree for {identity}")
            elif terminal["early_eight"] and not terminal["foul"]:
                raise ValueError(f"Early 8 cannot be legal for {identity}")
            kind = ("legal" if not terminal["foul"] else
                    "scratch" if terminal["scratch"] else
                    "early" if terminal["early_eight"] else "other_foul")
            shooter = "actor" if terminal["player"] == seat else "qwen"
            eight[f"{shooter}_{kind}"] += 1
            if terminal["phase_before"] == "break":
                eight[f"{shooter}_eight_on_break"] += 1
        elif terminal is not None:
            raise ValueError(f"Non-8 finish has terminal 8 event for {identity}")
        groups = summary.get("groups")
        if (not isinstance(groups, list) or len(groups) != 2 or
                groups not in (["open", "open"], ["solids", "stripes"],
                               ["stripes", "solids"])):
            raise ValueError(f"Invalid group assignments for {identity}")
        for name in ("actor_fouls", "qwen_fouls", "actor_called_pots", "qwen_called_pots"):
            _count(summary.get(name), name, shots)
        seen[identity] = (float(reward), summary)
        endings[ending] += 1
    if set(seen) != expected:
        missing = expected - set(seen)
        raise ValueError(f"Missing {len(missing)} paired games; first {min(missing)}")

    rewards = [item[0] for item in seen.values()]
    pair_scores = [(seen[seed, 0][0] + seen[seed, 1][0]) / 2
                   for seed in range(SEED_BASE, SEED_BASE + RACKS)]
    rng = random.Random(20261126)
    samples = sorted(sum(rng.choices(pair_scores, k=RACKS)) / RACKS
                     for _ in range(5000))
    summaries = [item[1] for item in seen.values()]
    pair_outcomes = Counter(
        "actor_sweep" if seen[seed, 0][0] == seen[seed, 1][0] == 1.0 else
        "qwen_sweep" if seen[seed, 0][0] == seen[seed, 1][0] == 0.0 else
        "split" if {seen[seed, 0][0], seen[seed, 1][0]} == {0.0, 1.0} else
        "draw_involved"
        for seed in range(SEED_BASE, SEED_BASE + RACKS)
    )
    return {
        "games": len(rewards), "racks": RACKS,
        "actor_wins": rewards.count(1.0), "qwen_wins": rewards.count(0.0),
        "draws": rewards.count(0.5),
        "actor_match_score": round(sum(rewards) / len(rewards), 4),
        "paired_rack_bootstrap_95_percent_interval":
            [round(samples[125], 4), round(samples[4874], 4)],
        "by_actor_seat": {
            str(seat): {
                "actor_wins": sum(seen[seed, seat][0] == 1.0
                                  for seed in range(SEED_BASE, SEED_BASE + RACKS)),
                "qwen_wins": sum(seen[seed, seat][0] == 0.0
                                 for seed in range(SEED_BASE, SEED_BASE + RACKS)),
                "draws": sum(seen[seed, seat][0] == 0.5
                             for seed in range(SEED_BASE, SEED_BASE + RACKS)),
            } for seat in (0, 1)},
        "paired_rack_outcomes": dict(pair_outcomes),
        "endings": dict(endings),
        "terminal_eight_outcomes": dict(eight),
        "eight_on_break": dict(break_eight),
        "one_shot_games": sum(row["shots"] == 1 for row in summaries),
        "one_shot_legal_eight_wins": sum(
            row["shots"] == 1 and row["ending"] == "eight_ball" and
            not row["terminal_shot"]["foul"] for row in summaries),
        "one_shot_share": round(sum(row["shots"] == 1 for row in summaries) /
                                len(summaries), 4),
        "open_group_finishes": sum(row["groups"] == ["open", "open"]
                                   for row in summaries),
        "mean_shots": round(sum(row["shots"] for row in summaries) / len(summaries), 2),
        "actor_fouls": sum(row["actor_fouls"] for row in summaries),
        "qwen_fouls": sum(row["qwen_fouls"] for row in summaries),
        "actor_called_pots": sum(row["actor_called_pots"] for row in summaries),
        "qwen_called_pots": sum(row["qwen_called_pots"] for row in summaries),
    }
