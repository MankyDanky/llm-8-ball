"""Focused offline checks for the revised dual-reward candidate and its gates."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from diverse_collection_v18_signal.report import signal_summary
from diverse_collection_v18_train.selection import generate_manifest as v18_base_manifest
from diverse_collection_v19_train.reward import grade_response
from diverse_collection_v19_train.selection import (
    generate_manifest, manifest, qualified_from_regrade,
)
from diverse_collection_v19_train.signal import ALT_OUTCOMES, regraded_signal
from diverse_collection_v19_train.spec import build_spec
from diverse_collection_v5.selection import selected_state
import diverse_collection_v19_train_run as runner


ROOT = Path(__file__).resolve().parents[1]
PROFILE = "pilot-v14-4096"
EVAL_ID = "evr_3b45c559a3d54d13a949568976b1ce94"


def full_regrade() -> dict:
    native = json.loads((ROOT / f".trajectory-v18-signal-full1608-{PROFILE}-offline-state.json")
                        .read_text())
    old = signal_summary(list(native["rows"].values()), "full1608", PROFILE)
    return regraded_signal(PROFILE, EVAL_ID, old)


class V19CandidateTests(unittest.TestCase):
    def test_original_failure_is_visible_and_new_signal_is_measured(self) -> None:
        result = full_regrade()
        self.assertFalse(result["original_v18_signal_gates_pass"])
        self.assertEqual(result["original_v18_weighted_eligibility"], .215328)
        self.assertEqual(result["native_actions_regraded"], 1608)
        self.assertEqual(result["eligible_train_groups"], 49)
        self.assertEqual(result["eligible_development_groups"], 29)
        self.assertEqual(result["qualifying_hard_or_rare_states"], 40)
        self.assertEqual(result["qualified_anchors"], 9)
        self.assertEqual((result["weighted_eligible_numerator"],
                          result["weighted_train_tasks"]), (249, 674))
        self.assertTrue(result["all_gates_pass"])
        self.assertEqual(len(qualified_from_regrade(result)), 40)

    def test_manifest_keeps_v18_public_states_and_only_changes_weights(self) -> None:
        result = full_regrade()
        new = generate_manifest(qualified_from_regrade(result))
        old = v18_base_manifest()
        key = lambda r: (r["split"], r["source"], r["source_task_id"])
        old_by_key = {key(row): row for row in old["rows"]}
        for row in new["rows"]:
            previous = old_by_key[key(row)]
            self.assertEqual(row["rack_seed"], previous["rack_seed"])
            self.assertEqual(row["state_sha256"], previous["state_sha256"])
            self.assertEqual(row["geometry_sha256"], previous["geometry_sha256"])
        self.assertEqual(new, manifest())
        spec = build_spec(PROFILE)
        self.assertEqual(sum(t.split == "train" for t in spec.tasks), 674)
        self.assertEqual(sum(t.split == "test" for t in spec.tasks), 72)
        self.assertEqual(len({t.name for t in spec.tasks}), 746)

    def test_dual_reward_physically_replays_a_disagreement(self) -> None:
        rows = json.loads((ROOT / f".trajectory-v18-signal-full1608-{PROFILE}-offline-state.json")
                          .read_text())["rows"]
        alternate = json.loads(ALT_OUTCOMES.read_text())["outcomes_by_trajectory_id"]
        tid, alt = next((tid, alt) for tid, alt in alternate.items()
                        if alt is not None and
                        (rows[tid]["reward"] >= .9) != bool(alt["alternate_outcome"]))
        row = rows[tid]
        state = selected_state(row["source"], row["source_task_id"], row["split"])
        result = grade_response(json.dumps(row["action"]), state)
        self.assertEqual(result.alternate_winner, alt["alternate_winner"])
        self.assertEqual(result.alternate_outcome, alt["alternate_outcome"])
        self.assertEqual(result.primary.reward, row["reward"])
        self.assertLess(result.reward, 1.0)
        self.assertGreater(result.reward, 0.0)

    def test_failed_third_policy_cannot_be_frozen(self) -> None:
        result = full_regrade()
        with self.assertRaisesRegex(RuntimeError, "third-policy holdout audit has not passed"):
            runner._alignment_audits(PROFILE, {"eval_id": EVAL_ID}, result)
        self.assertFalse(runner.GATE_RECEIPT.is_file())


if __name__ == "__main__":
    unittest.main()
