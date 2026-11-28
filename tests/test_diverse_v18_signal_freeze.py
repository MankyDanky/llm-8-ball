"""Offline tests for the mined v18 manifest seal and its provenance gates."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import diverse_collection_v18_signal_freeze as freeze
from diverse_collection_v18_mining.selection import manifest as mining_manifest
from diverse_collection_v18_signal.manifest import V6_SCENARIOS, validate_manifest


class V18SignalFreezeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.provisional = freeze._provisional()
        promotion = {
            "games": 200, "candidate_wins": 149,
            "rack_bootstrap_95_interval": [.68, .805],
            "seat_scores": {"0": .8, "1": .69},
            "cohort_scores": {"break": .74, "post": .75},
            "invalid_actor_shots": 0, "invalid_fixed_shots": 0,
            "draws": 0, "shot_limit_draws": 0,
            "candidate_foul_rate": .123332, "fixed_foul_rate": .101152,
            "predeclared_checkpoint_promotion_gate": {"passed": False},
        }
        cls.decision = {
            "selected_live_profile": "step49-league-v4-4096",
            "selected_training_profile": "pilot-v14-4096",
            "v17_promotion_passed": False,
            "experimental_parent": True,
            "experimental_parent_gate": freeze.experimental_parent_gate(
                promotion, 200, 0),
            "v17_candidate_foul_rate": .123332,
            "v17_fixed_foul_rate": .101152,
            "v17_foul_rate_gap": .02218,
        }
        candidates = mining_manifest()["candidate_ids_by_scenario"]
        cls.nominations = {
            "candidate_ids_by_scenario": candidates,
            "selected_ids_by_scenario": {
                scenario: source_ids[:5] for scenario, source_ids in candidates.items()},
        }
        cls.sealed = freeze.build_sealed_manifest(
            cls.provisional, cls.nominations, "pilot-v14-4096",
            v17_decision=cls.decision,
            mining_report_sha256="a" * 64, mining_eval_id="evr_mining",
            v17_confirm_report_sha256="b" * 64,
            v17_confirm_eval_id="evr_confirm")

    def test_seal_preserves_protected_tables_and_chooses_five_mined_train_tables(self) -> None:
        old = self.provisional["modes"]["full1608"]
        full = self.sealed["modes"]["full1608"]
        validate_manifest(self.sealed)
        self.assertEqual([row for row in full if row["split"] == "test" and
                          row["source"] == "v6"],
                         [row for row in old if row["split"] == "test" and
                          row["source"] == "v6"])
        self.assertEqual([row for row in full if row["source"] == "v1"],
                         [row for row in old if row["source"] == "v1"])
        self.assertEqual(Counter(row["bucket"] for row in full),
                         {"hard-provisional": 75, "anchor": 30,
                          "development": 60, "rare": 36})
        for scenario in V6_SCENARIOS:
            hard = [row["source_task_id"] for row in full
                    if row["scenario"] == scenario and
                    row["bucket"] == "hard-provisional"]
            self.assertEqual(hard, self.nominations["selected_ids_by_scenario"][scenario])
        self.assertEqual(len({row["rack_seed"] for row in full}), 201)
        self.assertEqual(len({row["state_sha256"] for row in full}), 201)
        self.assertEqual(len({row["geometry_sha256"] for row in full}), 201)
        self.assertFalse({row["rack_seed"] for row in full if row["split"] == "train"} &
                         {row["rack_seed"] for row in full if row["split"] == "test"})
        self.assertEqual(self.sealed["selected_live_profile"], "step49-league-v4-4096")
        self.assertEqual(self.sealed["selected_training_profile"], "pilot-v14-4096")
        self.assertFalse(self.sealed["v17_promotion_passed"])
        self.assertTrue(self.sealed["experimental_parent"])
        self.assertEqual(self.sealed["v17_foul_rate_gap"], .02218)
        changed = json.loads(json.dumps(self.sealed))
        changed["experimental_parent_gate"]["checks"]["native_200_of_200"] = False
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_manifest(changed)

    def test_build_is_deterministic_and_rejects_outside_candidates(self) -> None:
        again = freeze.build_sealed_manifest(
            self.provisional, self.nominations, "pilot-v14-4096",
            v17_decision=self.decision,
            mining_report_sha256="a" * 64, mining_eval_id="evr_mining",
            v17_confirm_report_sha256="b" * 64,
            v17_confirm_eval_id="evr_confirm")
        self.assertEqual(again, self.sealed)
        changed = json.loads(json.dumps(self.nominations))
        changed["selected_ids_by_scenario"][V6_SCENARIOS[0]][0] = -1
        with self.assertRaisesRegex(ValueError, "five of eight"):
            freeze.build_sealed_manifest(
                self.provisional, changed, "pilot-v14-4096",
                v17_decision=self.decision,
                mining_report_sha256="a" * 64, mining_eval_id="evr_mining",
                v17_confirm_report_sha256="b" * 64,
                v17_confirm_eval_id="evr_confirm")

    def test_mining_report_requires_pinned_bytes_and_nomination_rule(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report_path = root / "mining.json"
            report = {
                "version": "diverse-v18-native-mining-report-v1",
                "profile": "pilot-v14-4096", "eval_id": "evr_mining",
                "bench_id": "bm_mining", "runtime_sha256": "runtime",
                "manifest_sha256": freeze._sha(freeze.MINING_MANIFEST_PATH.read_bytes()),
                "checkpoint_id": freeze.PILOT_CHECKPOINT_ID,
                "summary": self.nominations, "rows": [],
            }
            raw = (json.dumps(report, sort_keys=True) + "\n").encode()
            report_path.write_bytes(raw)
            state = {
                "report_sha256": hashlib.sha256(raw).hexdigest(),
                "eval_id": "evr_mining", "bench_id": "bm_mining",
                "runtime_sha256": "runtime",
                "manifest_sha256": report["manifest_sha256"],
                "checkpoint_id": freeze.PILOT_CHECKPOINT_ID,
            }
            (root / freeze.MINING_STATE_TEMPLATE.format(profile=report["profile"])).write_text(
                json.dumps(state))
            with patch.object(freeze, "ROOT", root), \
                    patch.object(freeze, "nominate", return_value=self.nominations):
                self.assertEqual(freeze.validate_mining_report(report_path)[1],
                                 state["report_sha256"])
                with patch.object(freeze, "nominate", return_value={"changed": True}):
                    with self.assertRaisesRegex(ValueError, "pinned native replay"):
                        freeze.validate_mining_report(report_path)
                report_path.write_text(json.dumps({**report, "rows": [{}]}))
                with self.assertRaisesRegex(ValueError, "pinned native replay"):
                    freeze.validate_mining_report(report_path)

    def test_v17_decision_is_recomputed_and_profile_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report_path = root / "confirm.json"
            state_path = root / "state.json"
            promotion = {
                "stage": "confirm", "games": 200,
                "candidate_wins": 149,
                "rack_bootstrap_95_interval": [.68, .805],
                "seat_scores": {"0": .8, "1": .69},
                "cohort_scores": {"break": .74, "post": .75},
                "invalid_actor_shots": 0, "invalid_fixed_shots": 0,
                "draws": 0, "shot_limit_draws": 0,
                "candidate_foul_rate": .123332,
                "fixed_foul_rate": .101152,
                "predeclared_checkpoint_promotion_gate": {"passed": False},
            }
            report = {"run_id": "evr_confirm", "bench_id": "bm_confirm",
                      "candidate_checkpoint_id": freeze.PILOT_CHECKPOINT_ID,
                      "native_env_done": 200, "failed_rollouts": 0,
                      "promotion": promotion, "rows": []}
            raw = (json.dumps(report, sort_keys=True) + "\n").encode()
            report_path.write_bytes(raw)
            state = {"reports": {"confirm": {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "eval_id": "evr_confirm"}},
                "evals": {"confirm": {"eval_id": "evr_confirm"}},
                "specs": {"confirm": {"bench_id": "bm_confirm"}}}
            state_path.write_text(json.dumps(state))
            with patch.object(freeze, "V17_STATE", state_path), \
                    patch.object(freeze, "promotion_summary", return_value=promotion):
                decision = freeze.validate_v17_decision(report_path)[0]
                self.assertEqual(decision["selected_live_profile"],
                                 "step49-league-v4-4096")
                self.assertEqual(decision["selected_training_profile"],
                                 "pilot-v14-4096")
                self.assertFalse(decision["v17_promotion_passed"])
                self.assertTrue(decision["experimental_parent"])
                self.assertTrue(decision["experimental_parent_gate"]["passed"])
                self.assertEqual(decision["v17_foul_rate_gap"], .02218)
                with patch.object(freeze, "promotion_summary", return_value={"changed": True}):
                    with self.assertRaisesRegex(ValueError, "pinned strict"):
                        freeze.validate_v17_decision(report_path)

    def test_experimental_gate_rejects_weak_wins_or_non_foul_failure(self) -> None:
        promotion = {
            "games": 200, "candidate_wins": 149,
            "rack_bootstrap_95_interval": [.68, .805],
            "seat_scores": {"0": .8, "1": .69},
            "cohort_scores": {"break": .74, "post": .75},
            "invalid_actor_shots": 0, "invalid_fixed_shots": 0,
            "draws": 0, "shot_limit_draws": 0,
            "candidate_foul_rate": .123332, "fixed_foul_rate": .101152,
            "predeclared_checkpoint_promotion_gate": {"passed": False},
        }
        self.assertTrue(freeze.experimental_parent_gate(promotion, 200, 0)["passed"])
        self.assertFalse(freeze.experimental_parent_gate(
            {**promotion, "candidate_wins": 139}, 200, 0)["passed"])
        self.assertFalse(freeze.experimental_parent_gate(
            {**promotion, "candidate_foul_rate": .09}, 200, 0)["passed"])
        self.assertFalse(freeze.experimental_parent_gate(promotion, 199, 0)["passed"])

    def test_local_seal_pins_bytes_and_keeps_provisional_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_path = root / "manifest.json"
            source_path = root / "manifest.py"
            snapshot_path = root / "manifest.provisional.v3.json"
            provisional_source = (freeze.PROVISIONAL_SNAPSHOT
                                  if freeze.PROVISIONAL_SNAPSHOT.is_file()
                                  else freeze.MANIFEST_PATH)
            manifest_path.write_bytes(provisional_source.read_bytes())
            source_path.write_text(freeze.MANIFEST_SOURCE.read_text())
            raw = (json.dumps(self.sealed, sort_keys=True, indent=2) + "\n").encode()
            expected_sha = hashlib.sha256(raw).hexdigest()
            with patch.object(freeze, "ROOT", root), \
                    patch.object(freeze, "MANIFEST_PATH", manifest_path), \
                    patch.object(freeze, "MANIFEST_SOURCE", source_path), \
                    patch.object(freeze, "PROVISIONAL_SNAPSHOT", snapshot_path):
                result = freeze.seal(self.sealed, {"sealed_manifest_sha256": expected_sha})
            self.assertFalse(result["already_sealed"])
            self.assertEqual(manifest_path.read_bytes(), raw)
            self.assertEqual(hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                             freeze.PROVISIONAL_SHA256)
            self.assertIn(f'EXPECTED_MANIFEST_SHA256 = "{expected_sha}"',
                          source_path.read_text())


if __name__ == "__main__":
    unittest.main()
