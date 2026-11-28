"""Local source-identity, prompt, native-ending, and package checks for v4."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from decision_v10.harness import game_from_state
from diverse_collection_v1.dataset import MANIFEST_PATH, WITNESS_PATH, load_state
from diverse_collection_v2.offline_audit import _candidate
from diverse_collection_v3.reward import grade_response
from diverse_collection_v4.harness import REWARD_NAME, run
from diverse_collection_v4.packaging import stage_runtime
from diverse_collection_v4.selection import selected_ids, selected_state
from diverse_collection_v4.spec import build_spec, task_spec
from league_v4.harness import observation as v4_observation
from physics_v3.prompt import SYSTEM_PROMPT
from prompt_v14 import observation


ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self, raw: str, finish_reason: str = "stop") -> None:
        self.raw = raw
        self.finish_reason = finish_reason
        self.requests: list[dict] = []
        self.rewards: list[dict] = []
        self.endings: list[tuple[str, str]] = []
        self.trajectories = SimpleNamespace(
            create=lambda: SimpleNamespace(tid="tid-v4-local"),
            log_reward=self._log_reward,
            complete=self._complete,
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=self.finish_reason,
            message=SimpleNamespace(content=self.raw),
        )])

    def _log_reward(self, tid: str, **kwargs) -> None:
        self.rewards.append({"tid": tid, **kwargs})

    def _complete(self, tid: str, *, termination_reason: str) -> None:
        self.endings.append((tid, termination_reason))


class PostBreakV4SpecTests(unittest.TestCase):
    def test_source_split_index_hash_and_balanced_repeats(self) -> None:
        source = json.loads(MANIFEST_PATH.read_text())
        spec = build_spec(repeats=8)
        self.assertEqual(len(spec.tasks), 256)
        self.assertEqual(len({task.name for task in spec.tasks}), 256)
        self.assertEqual(Counter(task.split for task in spec.tasks),
                         {"train": 192, "test": 64})
        for split, pairs in (("train", 12), ("test", 4)):
            ids = selected_ids(split)
            self.assertEqual(ids, tuple(3 * cycle + offset
                                        for cycle in range(pairs)
                                        for offset in (1, 2)))
            for task_id in ids:
                state = selected_state(task_id, split)
                self.assertEqual(state["state_sha256"],
                                 source["selected_state_sha256"][split][task_id])
                self.assertEqual(state["id"], task_id)
                self.assertIn(state["scenario"], {"safety", "position"})
                task = task_spec(task_id, split, repeat_index=7)
                self.assertIn(f"--task-id {task_id} --split {split}", task.run_command)
                self.assertIn(f"source-state-sha256-{state['state_sha256'][:32]}",
                              task.tags)
                self.assertIn("prompt-v14", task.tags)
        short = build_spec(train_pairs=2, test_pairs=1, repeats=2)
        self.assertEqual(len(short.tasks), 12)
        self.assertEqual(Counter(t.split for t in short.tasks),
                         {"train": 8, "test": 4})
        for kwargs in ({"train_pairs": 0}, {"train_pairs": 13},
                       {"test_pairs": 5}, {"repeats": 0},
                       {"repeats": 33}):
            with self.assertRaises(ValueError):
                build_spec(**kwargs)
        for split, task_id in (("train", 0), ("test", 3)):
            with self.assertRaises(ValueError):
                selected_state(task_id, split)

    def test_native_harness_uses_v14_public_prompt_and_corrected_grade(self) -> None:
        witnesses = json.loads(WITNESS_PATH.read_text())
        by_state = {(row["split"], row["state_sha256"]): row["shot"]
                    for row in witnesses}
        for split, task_id in (("train", 1), ("test", 2)):
            with self.subTest(split=split, task_id=task_id):
                state = selected_state(task_id, split)
                shot = by_state[(split, state["state_sha256"])]
                expected_grade = grade_response(json.dumps(shot), state)
                fake = FakeClient(json.dumps(shot))
                with patch("diverse_collection_v4.harness.Client", return_value=fake):
                    run(task_id, split, repeat_index=3)
                self.assertEqual(fake.endings, [("tid-v4-local", "ENV_DONE")])
                self.assertEqual(len(fake.requests), 1)
                self.assertEqual(fake.requests[0]["model"], "policy")
                self.assertEqual(fake.requests[0]["messages"][0]["content"],
                                 SYSTEM_PROMPT)
                prompt = fake.requests[0]["messages"][1]["content"]
                self.assertEqual(prompt, observation(game_from_state(state),
                                                     state["shot_index"]))
                self.assertTrue(prompt.startswith(v4_observation(
                    game_from_state(state), state["shot_index"])))
                self.assertIn("Guarded Pooltool public-table advice", prompt)
                self.assertNotIn(state["state_sha256"], prompt)
                self.assertNotIn("selection_witnesses", prompt)
                self.assertEqual(fake.rewards[0]["name"], REWARD_NAME)
                self.assertEqual(fake.rewards[0]["value"], expected_grade.reward)
                details = json.loads(fake.rewards[0]["explanation"])
                self.assertEqual(details["state_sha256"], state["state_sha256"])
                self.assertEqual(details["repeat_index"], 3)
                self.assertEqual(details["winner"], expected_grade.winner)
                self.assertEqual(details["first_event"],
                                 json.loads(json.dumps(expected_grade.first_event)))

    def test_foul_guard_and_native_endings(self) -> None:
        state = selected_state(10, "test")
        witness = next(row["shot"] for row in json.loads(WITNESS_PATH.read_text())
                       if row["split"] == "test" and
                       row["state_sha256"] == state["state_sha256"])
        foul_shot = _candidate(witness, state["scenario"])
        with patch("diverse_collection_v3.reward.continue_game",
                   side_effect=AssertionError("foul must stop before continuation")):
            foul = grade_response(json.dumps(foul_shot), state)
        self.assertTrue(foul.first_event["foul"])
        self.assertEqual(foul.kind, "first_shot_foul")
        self.assertEqual(foul.reward, 0.0)

        invalid = FakeClient('{"intent":"safety"}')
        with (patch("diverse_collection_v4.harness.Client", return_value=invalid),
              patch("diverse_collection_v4.harness.observation", return_value="public table")):
            run(1, "train")
        self.assertEqual(invalid.endings, [("tid-v4-local", "ENV_DONE")])
        self.assertEqual(invalid.rewards[0]["value"], 0)
        self.assertEqual(json.loads(invalid.rewards[0]["explanation"])["kind"],
                         "invalid_action")

        cutoff = FakeClient("{", "length")
        with (patch("diverse_collection_v4.harness.Client", return_value=cutoff),
              patch("diverse_collection_v4.harness.observation", return_value="public table")):
            run(1, "train")
        self.assertEqual(cutoff.endings, [("tid-v4-local", "TRUNCATION")])
        self.assertEqual(cutoff.rewards, [])

        error = FakeClient('{"intent":"safety"}')
        with (patch("diverse_collection_v4.harness.Client", return_value=error),
              patch("diverse_collection_v4.harness.observation", return_value="public table"),
              patch("diverse_collection_v4.harness.grade_response",
                    side_effect=RuntimeError("continuation cap"))):
            with self.assertRaisesRegex(RuntimeError, "continuation cap"):
                run(1, "train")
        self.assertEqual(error.endings, [("tid-v4-local", "ERROR")])
        self.assertEqual(error.rewards, [])

    def test_staged_runtime_is_witness_free_and_importable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-postbreak-v4-test-") as folder:
            root = stage_runtime(folder)
            self.assertFalse(list(root.rglob("selection_witnesses.json")))
            self.assertFalse(list(root.rglob("offline_report.json")))
            for package, names in {
                "diverse_collection_v4": ("selection.json", "selection.py", "spec.py",
                                          "harness.py"),
                "prompt_v14": ("__init__.py", "advisory.py"),
                "prompt_v13": ("__init__.py", "advisory.py"),
                "diverse_collection_v3": ("reward.py",),
            }.items():
                for name in names:
                    self.assertEqual((root / package / name).read_bytes(),
                                     (ROOT / package / name).read_bytes())
            env = {**os.environ, "PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                   "NUMBA_CPU_NAME": "generic"}
            script = (
                "from diverse_collection_v4.selection import selected_state; "
                "from diverse_collection_v4.harness import run; "
                "from diverse_collection_v4.spec import build_spec; "
                "from prompt_v14 import observation; "
                "from diverse_collection_v3.reward import grade_response; "
                "from decision_v10.harness import game_from_state; "
                "s=selected_state(2,'test'); "
                "o=observation(game_from_state(s),s['shot_index']); "
                "print(len(build_spec().tasks),s['scenario'],s['state_sha256'][:8], "
                "len(o),'Guarded Pooltool public-table advice' in o)"
            )
            result = subprocess.run([sys.executable, "-c", script], cwd=root,
                                    env=env, text=True, capture_output=True,
                                    check=True, timeout=60)
            self.assertTrue(result.stdout.strip().startswith("32 position "),
                            result.stdout)
            self.assertTrue(result.stdout.strip().endswith(" True"), result.stdout)


if __name__ == "__main__":
    unittest.main()
