"""Offline idempotency and candidate-freeze checks for the v11 launcher."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from break_gate_v11 import run as launcher


class BreakGateV11LauncherTests(unittest.TestCase):
    def test_plan_is_offline_and_pins_exact_scope(self) -> None:
        with patch.object(launcher, "checked_client",
                          side_effect=AssertionError("plan must remain offline")):
            with patch("sys.argv", ["break_gate_v11.run", "plan"]):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    launcher.main()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["spec"], "eight-ball-varied-break-v11")
        self.assertEqual(plan["test_games"], 200)
        self.assertEqual(plan["inference_options"]["temperature"], 0.0)
        self.assertEqual(plan["baseline_checkpoint_id"],
                         "cpt_1bd844a8-dc88-47e9-8163-04062e6c27d0")

    def test_reservations_are_stable_and_v10_selection_is_required(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-break-v11-state-test-") as directory:
            state = Path(directory) / "break-state.json"
            final_state = Path(directory) / "final-state.json"
            with patch.object(launcher, "STATE", state), patch.object(
                    launcher, "V10_STATE", final_state):
                request = {"kind": "eval", "bench_id": "bm_break", "checkpoint_id": "cpt_one"}
                first_key, first = launcher.reserve(request)
                second_key, second = launcher.reserve(request)
                self.assertEqual(first_key, second_key)
                self.assertEqual(first["idempotency_key"], second["idempotency_key"])
                self.assertEqual(len(launcher.read_state()["operations"]), 1)
                with self.assertRaises(RuntimeError):
                    launcher.freeze_candidate(
                        digest="hash", bench_id="bm_break",
                        training_id="trn_candidate", checkpoint_id="cpt_candidate")
                final_state.write_text(json.dumps({"selection": {
                    "training_id": "trn_candidate", "checkpoint_id": "cpt_candidate",
                    "bench_id": "bm_final", "runtime_digest": "hash_final"}}))
                selected = launcher.freeze_candidate(
                    digest="hash", bench_id="bm_break",
                    training_id="trn_candidate", checkpoint_id="cpt_candidate")
                self.assertEqual(selected["checkpoint_id"], "cpt_candidate")
                with self.assertRaises(RuntimeError):
                    launcher.freeze_candidate(
                        digest="hash", bench_id="bm_break",
                        training_id="trn_candidate", checkpoint_id="cpt_other")
                final_state.write_text(json.dumps({"selection": {
                    "training_id": "trn_other", "checkpoint_id": "cpt_other"}}))
                with self.assertRaises(RuntimeError):
                    launcher.freeze_candidate(
                        digest="hash", bench_id="bm_break",
                        training_id="trn_candidate", checkpoint_id="cpt_candidate")


if __name__ == "__main__":
    unittest.main()
