"""Focused offline gates for fixed-prompt v18 train-only mining."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from decision_v10.harness import game_from_state
from diverse_collection_v5.reward import grade_response
from diverse_collection_v3.reward import HybridGrade
from diverse_collection_v18_mining.harness import REWARD_NAME, run
from diverse_collection_v18_mining.packaging import stage_runtime
from diverse_collection_v18_mining.protocol import PROFILES, shot_messages
from diverse_collection_v18_mining.selection import (MANIFEST_PATH, V6_SCENARIOS,
                                                     manifest, make_manifest,
                                                     pinned_state)
from diverse_collection_v18_mining.spec import build_spec
from diverse_collection_v18_mining_run import (CAP_PER_PROFILE, EVAL_OPTIONS,
                                               MIN_PROTECTED_WITH_MINING,
                                               NATIVE_SHOTS_PER_PROFILE,
                                               budget_guard, nominate,
                                               replay_native)
from physics_v3.prompt import SYSTEM_PROMPT


class V18MiningTests(unittest.TestCase):
    def test_frozen_manifest_is_train_only_and_diverse(self):
        saved = manifest()
        self.assertEqual(saved, make_manifest())
        self.assertTrue(saved["train_split_only"])
        self.assertEqual(len(saved["tables"]), 120)
        self.assertEqual(set(saved["candidate_ids_by_scenario"]), set(V6_SCENARIOS))
        self.assertTrue(all(len(ids) == 8 for ids in
                            saved["candidate_ids_by_scenario"].values()))
        self.assertEqual(len({row["rack_seed"] for row in saved["tables"]}), 120)
        self.assertEqual(len({row["state_sha256"] for row in saved["tables"]}), 120)
        self.assertEqual(saved["audit"]["test_tables_used_for_ranking"], 0)
        self.assertEqual(len(MANIFEST_PATH.read_bytes()), MANIFEST_PATH.stat().st_size)
        with self.assertRaises(ValueError):
            pinned_state(999999999)

    def test_one_task_per_exact_prompt_and_full_control(self):
        self.assertEqual(len(PROFILES), 2)
        self.assertEqual(NATIVE_SHOTS_PER_PROFILE, 240)
        self.assertEqual(EVAL_OPTIONS["val_num_tasks"], 120)
        self.assertEqual(EVAL_OPTIONS["val_trajectories_per_task"], 2)
        self.assertEqual(EVAL_OPTIONS["val_max_concurrent_trajectories"], 32)
        self.assertEqual(EVAL_OPTIONS["max_output_tokens_per_turn"], 4096)
        self.assertEqual(EVAL_OPTIONS["temperature"], 1.0)
        for profile in PROFILES:
            spec = build_spec(profile)
            self.assertEqual(len(spec.tasks), 120)
            self.assertEqual(len({task.name for task in spec.tasks}), 120)
            self.assertEqual({task.split for task in spec.tasks}, {"train"})
            self.assertTrue(all(profile in task.run_command for task in spec.tasks))
            self.assertTrue(all("full-control-v3" in task.tags for task in spec.tasks))
        state = pinned_state(manifest()["tables"][0]["source_task_id"])
        for profile, config in PROFILES.items():
            first = shot_messages(state, profile)
            second = shot_messages(state, profile)
            self.assertEqual(first, second)
            self.assertEqual(first[0]["content"], SYSTEM_PROMPT)
            game = game_from_state(state)
            game.bot_prompt = config["bot_prompt"]
            game.history = [{}] * state["shot_index"]
            self.assertEqual(first[1]["content"], game.bot_user_prompt())
            self.assertIn("side_spin", first[1]["content"])
            self.assertIn("top_spin", first[1]["content"])
            self.assertIn("elevation_deg", first[1]["content"])

    def test_runtime_contains_manifest_without_private_witness(self):
        with tempfile.TemporaryDirectory() as folder:
            root = stage_runtime(folder)
            self.assertTrue((root / "diverse_collection_v18_mining" /
                             "manifest.json").is_file())
            self.assertFalse(list(Path(root).rglob("selection_witnesses.json")))
            self.assertEqual((root / "play" / "server.py").read_bytes(),
                             (Path(__file__).resolve().parents[1] /
                              "play" / "server.py").read_bytes())
            self.assertEqual((root / "play" / "rack.py").read_bytes(),
                             (Path(__file__).resolve().parents[1] /
                              "play" / "rack.py").read_bytes())
            script = ("from diverse_collection_v18_mining.selection import "
                      "manifest, pinned_state\n"
                      "from diverse_collection_v18_mining.protocol import shot_messages\n"
                      "from play.server import Game\n"
                      "assert hasattr(Game, 'bot_user_prompt')\n"
                      "state = pinned_state(manifest()['tables'][0]['source_task_id'])\n"
                      "for profile in ('pilot-v14-4096', 'step49-league-v4-4096'):\n"
                      "    messages = shot_messages(state, profile)\n"
                      "    assert len(messages) == 2 and 'Match shot' in messages[1]['content']\n"
                      "print('staged v18 prompts ready')\n")
            result = subprocess.run(
                [sys.executable, "-c", script], cwd=root,
                env={**os.environ, "PYTHONPATH": str(root)},
                check=True, capture_output=True, text=True, timeout=30)
            self.assertIn("staged v18 prompts ready", result.stdout)

    def test_native_replay_rejects_changed_prompt_or_reward(self):
        # An invalid answer grades zero immediately, making the strict native
        # envelope test fast without creating a mocked physical result.
        source_id = manifest()["tables"][0]["source_task_id"]
        state = pinned_state(source_id)
        profile = "pilot-v14-4096"
        raw = "invalid JSON"
        grade = grade_response(raw, state)
        self.assertEqual(grade.reward, 0.0)
        messages = shot_messages(state, profile)
        messages.append({"role": "assistant", "content": raw})
        native_messages = [SimpleNamespace(**message) for message in messages]
        explanation = {"source": "v6", "source_task_id": source_id,
                       "split": "train", "scenario": state["scenario"],
                       "state_sha256": state["state_sha256"],
                       "profile": profile, **grade.summary()}
        item = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                               reward=grade.reward, trajectory_id="native-1")
        detail = SimpleNamespace(
            trajectory_id="native-1",
            steps=[SimpleNamespace(messages=native_messages, has_error=False)],
            reward_components=[SimpleNamespace(name=REWARD_NAME,
                                               value=grade.reward,
                                               explanation=json.dumps(explanation))])
        row = replay_native(item, detail, profile, source_id)
        self.assertFalse(row["schema_valid"])
        altered = copy.deepcopy(detail)
        altered.steps[0].messages[1].content += " restricted choice"
        with self.assertRaises(RuntimeError):
            replay_native(item, altered, profile, source_id)
        altered = copy.deepcopy(detail)
        altered.reward_components[0].explanation = json.dumps(
            {**explanation, "reward": 1.0})
        with self.assertRaises(RuntimeError):
            replay_native(item, altered, profile, source_id)

    def test_continuation_divergence_keeps_native_reward_with_strict_first_shot(self):
        source_id = manifest()["tables"][0]["source_task_id"]
        state = pinned_state(source_id)
        profile = "pilot-v14-4096"
        local = HybridGrade(.086716, "continued_game", True, .86716,
                            "clean_defensive_leave", 0.0, 1 - state["turn"],
                            10, {"foul": False, "winner_after": None,
                                 "pocket_events": (("cue", "tl"),)},
                            {"opponent_after": .2})
        native = json.loads(json.dumps(local.summary()))
        native.update(reward=.986716, continuation_outcome=1.0,
                      winner=state["turn"], followup_shots=12)
        explanation = {"source": "v6", "source_task_id": source_id,
                       "split": "train", "scenario": state["scenario"],
                       "state_sha256": state["state_sha256"],
                       "profile": profile, **native}
        transcript = [SimpleNamespace(**message)
                      for message in shot_messages(state, profile)]
        transcript.append(SimpleNamespace(role="assistant", content="valid shot"))
        item = SimpleNamespace(status="completed", termination_reason="ENV_DONE",
                               reward=.986716, trajectory_id="native-diverged")
        detail = SimpleNamespace(
            trajectory_id="native-diverged",
            steps=[SimpleNamespace(messages=transcript, has_error=False)],
            reward_components=[SimpleNamespace(name=REWARD_NAME,
                                               value=.986716,
                                               explanation=json.dumps(explanation))])
        with patch("diverse_collection_v18_mining_run.grade_response", return_value=local), \
                patch("diverse_collection_v18_mining_run.parse_shot",
                      return_value=SimpleNamespace(payload={"angle_deg": 5})):
            row = replay_native(item, detail, profile, source_id)
            self.assertEqual(row["reward"], .986716)
            self.assertEqual(row["local_reward"], .086716)
            self.assertTrue(row["continuation_diverged"])
            self.assertEqual(row["continuation_mismatch_fields"],
                             ["continuation_outcome", "followup_shots", "reward", "winner"])
            altered = copy.deepcopy(detail)
            changed = json.loads(altered.reward_components[0].explanation)
            changed["reward"] = .5
            altered.reward_components[0].value = .5
            altered.reward_components[0].explanation = json.dumps(changed)
            with self.assertRaisesRegex(RuntimeError, "reward value"):
                replay_native(item, altered, profile, source_id)
            altered = copy.deepcopy(detail)
            changed = json.loads(altered.reward_components[0].explanation)
            changed["first_event"]["foul"] = True
            altered.reward_components[0].explanation = json.dumps(changed)
            with self.assertRaisesRegex(RuntimeError, "first-shot"):
                replay_native(item, altered, profile, source_id)

    def test_harness_logs_native_reward_and_truncation(self):
        source_id = manifest()["tables"][0]["source_task_id"]
        fake = MagicMock()
        fake.trajectories.create.return_value.tid = "fake-1"
        fake.chat.completions.create.return_value.choices = [SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="invalid JSON"))]
        with patch("diverse_collection_v18_mining.harness.Client", return_value=fake):
            run(source_id, "step49-league-v4-4096")
        fake.trajectories.log_reward.assert_called_once()
        fake.trajectories.complete.assert_called_once_with(
            "fake-1", termination_reason="ENV_DONE")
        call = fake.trajectories.log_reward.call_args
        self.assertEqual(call.kwargs["name"], REWARD_NAME)
        self.assertEqual(call.kwargs["value"], 0.0)
        self.assertEqual(json.loads(call.kwargs["explanation"])["profile"],
                         "step49-league-v4-4096")
        truncated = MagicMock()
        truncated.trajectories.create.return_value.tid = "fake-2"
        truncated.chat.completions.create.return_value.choices = [SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content="{}"))]
        with patch("diverse_collection_v18_mining.harness.Client", return_value=truncated):
            run(source_id, "pilot-v14-4096")
        truncated.trajectories.log_reward.assert_not_called()
        truncated.trajectories.complete.assert_called_once_with(
            "fake-2", termination_reason="TRUNCATION")

    def test_two_draw_nominations_prefer_clean_winner_signal(self):
        rows = []
        profile = "pilot-v14-4096"
        for scenario, ids in manifest()["candidate_ids_by_scenario"].items():
            for rank, source_id in enumerate(ids):
                state = pinned_state(source_id)
                for draw in range(2):
                    rows.append({"trajectory_id": f"fake-{source_id}-{draw}",
                                 "source_task_id": source_id,
                                 "scenario": scenario,
                                 "rack_seed": state["rack_seed"],
                                 "state_sha256": state["state_sha256"],
                                 "profile": profile,
                                 "schema_valid": True,
                                 "first_shot_foul": False,
                                 "action": {"angle_deg": 10 + draw if rank == 7
                                            else 10},
                                 "reward": .9 if rank == 7 and draw else .1,
                                 "winner": 1 - state["turn"] if rank == 7 and draw
                                           else state["turn"],
                                 "first_shot_tactical_verified": True,
                                 "native_reward_arithmetic_verified": True,
                                 "continuation_diverged": False})
        report = nominate(rows, profile)
        for scenario, ids in report["selected_ids_by_scenario"].items():
            self.assertEqual(len(ids), 5)
            self.assertIn(manifest()["candidate_ids_by_scenario"][scenario][7], ids)
        self.assertEqual(report["tables_with_clean_winner_variation"], 15)
        rows[0]["profile"] = "wrong"
        with self.assertRaises(RuntimeError):
            nominate(rows, profile)
        rows[0]["profile"] = profile
        for row in rows[:5]:
            row["continuation_diverged"] = True
        with self.assertRaisesRegex(RuntimeError, "continuation mismatch gate"):
            nominate(rows, profile)

    def test_budget_guard_preserves_two_profile_hold(self):
        self.assertEqual(CAP_PER_PROFILE, Decimal("2"))
        self.assertEqual(MIN_PROTECTED_WITH_MINING, Decimal("517.3128"))
        now = datetime.now(timezone.utc).isoformat()
        fake_client = MagicMock()
        with patch("diverse_collection_v18_mining_run.budget_v16.reconciled_pilot_bill",
                   return_value=(Decimal("1.3155785999"), Decimal("0.6554915732"))), \
             patch("diverse_collection_v18_mining_run.posted_mining_bills",
                   return_value={key: Decimal(0) for key in PROFILES}):
            with self.assertRaises(RuntimeError):
                budget_guard(fake_client, None, None)
            with self.assertRaises(RuntimeError):
                budget_guard(fake_client, "510", now)
            with self.assertRaises(RuntimeError):
                budget_guard(fake_client, "515", now)
            allowed = budget_guard(fake_client, "536.38", now)
        self.assertEqual(allowed["floor_with_both_profiles_credits"], "517.3128")
        self.assertEqual(allowed["decisive_signal_screen_hold_credits"], "5")
        self.assertFalse(allowed["provider_dollar_or_rollout_autostop"])


if __name__ == "__main__":
    unittest.main()
