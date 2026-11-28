"""Offline checks for the read-only search reward counterfactual audit."""

from __future__ import annotations

import copy
import unittest

from search_guided_fallback_audit.audit import (
    attach_replays, summarize, unique_valid_samples,
)
from search_guided_fallback_audit.worker import canonical_json


def row(index: int, action: str, outcome: float, **scores: float) -> dict:
    return {
        "index": index, "scenario": f"state_{index}",
        "trajectory_id": f"traj_{index}_{action}_{outcome}",
        "schema_valid": True, "canonical_action": action,
        "raw": action, "state_sha256": f"sha_{index}",
        "first_event_v11": {"pocket_events": [("8", "rb")]},
        "outcome": outcome, "reward_v11": scores.get("source_reward", outcome),
        **{name: scores.get(name, 0.0) for name in (
            "source_reward", "search8_win", "search24_win", "ensemble_win",
            "transition_quality_v9", "combined_80_20")},
    }


class SearchGuidedFallbackAuditTests(unittest.TestCase):
    def test_tuple_array_json_parity(self) -> None:
        self.assertEqual(canonical_json({"p": [("8", "rb")]}),
                         canonical_json({"p": [["8", "rb"]]}))

    def test_summary_counts_only_valid_distinct_action_signal(self) -> None:
        rows = [
            row(0, "a", 1.0, source_reward=0.9, search8_win=1.0,
                search24_win=1.0, ensemble_win=1.0,
                transition_quality_v9=0.8, combined_80_20=0.96),
            row(0, "b", 0.0, source_reward=0.0, search8_win=0.0,
                search24_win=0.0, ensemble_win=0.0,
                transition_quality_v9=0.1, combined_80_20=0.02),
            row(1, "c", 0.0), row(1, "c", 0.0),
        ]
        summary = summarize(rows, states=2, repeats=2)
        self.assertEqual(summary["unique_valid_state_actions"], 3)
        self.assertEqual(summary["metrics"]["ensemble_win"]["states_with_material_variation"], 1)
        pairs = summary["metrics"]["ensemble_win"]["source_winner_pairwise_agreement"]
        self.assertEqual(pairs["action_pairs_with_different_source_winners"], 1)
        self.assertEqual(pairs["concordant"], 1)

    def test_same_action_must_have_same_native_first_event(self) -> None:
        rows = [row(0, "a", 0.0), row(0, "a", 0.0)]
        self.assertEqual(len(unique_valid_samples(rows)), 1)
        rows[1]["first_event_v11"] = {"pocket_events": []}
        with self.assertRaisesRegex(RuntimeError, "native first events"):
            unique_valid_samples(rows)

    def test_attach_replay_checks_event_and_formula(self) -> None:
        rows = [row(0, "a", 1.0)]
        valid_replay = {
            "index": 0, "canonical_action": "a", "state_sha256": "sha_0",
            "first_event": {"pocket_events": [["8", "rb"]]},
            "search8_win": 1.0, "search24_win": 0.0,
            "ensemble_win": 0.5, "transition_quality_v9": 0.5,
            "combined_80_20": 0.5,
        }
        attach_replays(rows, [valid_replay])
        self.assertEqual(rows[0]["ensemble_win"], 0.5)
        self.assertEqual(rows[0]["source_reward"], rows[0]["reward_v11"])
        corrupted = copy.deepcopy(valid_replay)
        corrupted["first_event"] = {"pocket_events": []}
        with self.assertRaisesRegex(RuntimeError, "native physics"):
            attach_replays([row(0, "a", 1.0)], [corrupted])
        corrupted = copy.deepcopy(valid_replay)
        corrupted["combined_80_20"] = 0.4
        with self.assertRaisesRegex(RuntimeError, "formula"):
            attach_replays([row(0, "a", 1.0)], [corrupted])


if __name__ == "__main__":
    unittest.main()
