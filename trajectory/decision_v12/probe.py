"""Opt-in, two-probe decision protocol on the playable guarded simulator.

Each probe starts from the exact same pinned pre-shot state. Its feedback is
limited to the immediate Game.play successor; no later frozen play is exposed
to the actor. A final shot still has every v3 control and is graded once from
that original state. The optional first-probe grade is calibration only.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass

from decision_v10.harness import _play_parsed, game_from_state
from decision_v11.harness import DecisionResult, FixedPolicy, evaluate_response
from league_v4.harness import observation
from physics_v2.engine import validate_task
from physics_v3.prompt import SYSTEM_PROMPT
from physics_v3.schema import parse_shot
from play.server import Game


PROBE_COUNT = 2
PROTOCOL_ID = "two-probe-guarded-physics-only-v2"
SYSTEM_PROBE_PROMPT = (
    SYSTEM_PROMPT + " You have exactly two non-mutating shot probes, then one "
    "final shot. All three shots start from the SAME original table state. "
    "For each turn return exactly one full-control v3 JSON shot. The probe "
    "feedback shows only its immediate simulated physics and legal successor. "
    "Use the feedback to choose a final shot; you may choose any legal shot, "
    "including one you did not probe. If probe 1 fouls, has invalid JSON, "
    "or misses its called pot, use probe 2 to test a materially different "
    "legal shot. The final shot remains fully unrestricted."
)


def _require_guard() -> None:
    # Game.play resolves these names in play.server. The live browser game
    # binds the guard there while staged runtimes additionally shim engine.
    # Checking physics_v2.engine.simulate alone would reject valid live play.
    game_globals = Game.play.__globals__
    if (getattr(game_globals.get("simulate"), "__module__", None) !=
            "physics_v8.guard" or
            getattr(game_globals.get("score"), "__module__", None) !=
            "physics_v8.guard"):
        raise RuntimeError("Shot probes require guarded Game.play physics")


def _round_trip(value: object) -> object:
    """Detach a JSON-compatible feedback snapshot from the mutable game."""
    return json.loads(json.dumps(value, separators=(",", ":"), allow_nan=False))


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ProbeRecord:
    raw: str
    feedback: dict
    first_event: dict | None


class ProbeSession:
    """Three actor turns, two preview shots and one final unrestricted shot."""

    def __init__(self, state: dict):
        _require_guard()
        self.state = state
        self.original = game_from_state(state)
        validate_task(self.original.task())
        self.records: list[ProbeRecord] = []
        self.finished = False
        self.original_observation = observation(
            self.original, state["shot_index"])

    def initial_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROBE_PROMPT},
            {"role": "user", "content":
             "Probe 1 of 2. Simulate a full-control shot from this table. "
             "The table remains unchanged after this probe.\n" +
             self.original_observation},
        ]

    def probe(self, raw: str) -> dict:
        if self.finished or len(self.records) >= PROBE_COUNT:
            raise RuntimeError("This probe session has no preview turns left")
        if not isinstance(raw, str):
            raise TypeError("Actor shot must be text")
        index = len(self.records) + 1
        game = game_from_state(self.state)
        validate_task(game.task())
        event = None
        try:
            parsed = parse_shot(raw, game.task())
        except (ValueError, KeyError, TypeError) as exc:
            feedback = {"probe": index, "schema_valid": False,
                        "error": str(exc), "original_state_sha256":
                        self.state["state_sha256"]}
        else:
            # A physical transition failure propagates. It is never disguised
            # as a bad actor action or a zero-quality preview.
            event = _play_parsed(game, parsed)
            successor = game.state()
            feedback = {
                "probe": index,
                "schema_valid": True,
                "original_state_sha256": self.state["state_sha256"],
                "first_hit": event["first_hit"],
                "foul": event["foul"],
                "scratch": event["scratch"],
                "called_pot": event["called_pot"],
                "pocketed": event["pocketed"],
                "winner_after": event["winner_after"],
                "next_turn": successor["turn"],
                "next_group": successor["groups"][successor["turn"]],
                "next_placement": successor["placement"],
                "next_legal_targets": successor["legal_targets"],
                "successor_balls": successor["balls"],
            }
        detached = _round_trip(feedback)
        self.records.append(ProbeRecord(raw, detached, _round_trip(event)))
        return detached

    def next_user_message(self, feedback: dict) -> str:
        if not self.records or feedback != self.records[-1].feedback:
            raise ValueError("Feedback must be the most recent exact probe result")
        if len(self.records) < PROBE_COUNT:
            directive = f"Probe {len(self.records) + 1} of {PROBE_COUNT}."
            if (not feedback["schema_valid"] or feedback.get("foul") or
                    (self.records[-1].first_event is not None and
                     self.records[-1].first_event["action"].get("call_ball") and
                     not feedback.get("called_pot"))):
                directive += (
                    " The first probe failed or fouled. Test a materially "
                    "different legal aim, call, placement, or power. All shot "
                    "controls remain available.")
        else:
            directive = "Final shot. This shot will be played and graded."
        return ("Exact immediate physics feedback from the last probe: " +
                json.dumps(feedback, separators=(",", ":"), allow_nan=False) +
                "\nThe ORIGINAL table is unchanged. " + directive +
                " Return one full-control v3 JSON shot from the original table.")

    def finalize(self, raw: str, *, policy: FixedPolicy,
                 grade_first_probe: bool = False) -> dict:
        if self.finished or len(self.records) != PROBE_COUNT:
            raise RuntimeError("Exactly two probes are required before a final shot")
        if not isinstance(raw, str):
            raise TypeError("Final actor shot must be text")
        self.finished = True
        replay = game_from_state(self.state)
        try:
            parsed = parse_shot(raw, replay.task())
        except (ValueError, KeyError, TypeError):
            parsed = None
            expected_final_event = None
        else:
            expected_final_event = _play_parsed(replay, parsed)
        final = evaluate_response(raw, self.state, policy=policy)
        if final.first_event != expected_final_event:
            raise AssertionError("Final event differs from guarded first-shot replay")
        first: DecisionResult | None = None
        first_reused = False
        if grade_first_probe:
            try:
                first_parsed = parse_shot(
                    self.records[0].raw, game_from_state(self.state).task())
            except (ValueError, KeyError, TypeError):
                first_parsed = None
            if (parsed is not None and first_parsed is not None and
                    parsed.payload == first_parsed.payload):
                # Frozen step-49 is deterministic on the same original state.
                # The final game already grades this exact physical action.
                first = final
                first_reused = True
            else:
                first = evaluate_response(self.records[0].raw, self.state,
                                          policy=policy)
            # Game.play reports pocket_events as tuple pairs. Probe records
            # are JSON-detached for exact actor-visible feedback, so compare
            # the same canonical JSON representation on both sides.
            if _round_trip(first.first_event) != self.records[0].first_event:
                raise AssertionError("First probe event differs from full-game replay")
        # The final event is independently replayed from the original state.
        # If it matches either probe, its immediate outcome must match too.
        for record in self.records:
            if (raw == record.raw and
                    _round_trip(final.first_event) != record.first_event):
                raise AssertionError("Final event differs from identical probe")
        return {"protocol_id": PROTOCOL_ID,
                "state_sha256": self.state["state_sha256"],
                "probe_count": len(self.records),
                "probes": [{"raw": record.raw, "feedback": record.feedback,
                            "first_event": record.first_event,
                            "raw_sha256": _digest(record.raw),
                            "action_sha256": _digest(record.first_event["action"])
                            if record.first_event else None,
                            "event_sha256": _digest(record.first_event)
                            if record.first_event else None}
                           for record in self.records],
                "final_raw": raw,
                "final_raw_sha256": _digest(raw),
                "final_action_sha256": _digest(final.first_event["action"])
                if final.first_event else None,
                "final_event_sha256": _digest(final.first_event)
                if final.first_event else None,
                "final": final.summary(),
                "first_probe_full_game_reused": first_reused,
                "first_probe_counterfactual": first.summary() if first else None}
