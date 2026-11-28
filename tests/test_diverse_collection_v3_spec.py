"""Native wiring, frozen split, and leak gates for the offline hybrid pilot."""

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
from diverse_collection_v1.dataset import WITNESS_PATH, count, load_state
from diverse_collection_v3.harness import REWARD_NAME, run
from diverse_collection_v3.packaging import stage_runtime
from diverse_collection_v3.reward import grade_response
from diverse_collection_v3.spec import build_spec, task_spec
from diverse_collection_v2.offline_audit import _candidate
from physics_v2.engine import TABLE, legal_targets
from physics_v3.schema import parse_shot
from prompt_v13 import observation


class FakeClient:
    def __init__(self, raw: str, finish_reason: str = "stop") -> None:
        self.raw = raw
        self.finish_reason = finish_reason
        self.requests: list[dict] = []
        self.rewards: list[dict] = []
        self.endings: list[tuple[str, str]] = []
        self.trajectories = SimpleNamespace(
            create=lambda: SimpleNamespace(tid="tid-local"),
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


class DiverseHybridSpecTests(unittest.TestCase):
    def test_first_shot_foul_is_zero_even_if_fixed_continuation_wins(self) -> None:
        # This frozen counterexample previously rewarded a foul with 0.9
        # because the 24-search continuation lost after receiving ball in hand.
        state = load_state(10, "test")
        witnesses = json.loads(WITNESS_PATH.read_text())
        witness = next(row["shot"] for row in witnesses
                       if row["split"] == "test" and
                       row["state_sha256"] == state["state_sha256"])
        foul_shot = _candidate(witness, state["scenario"])
        with patch("diverse_collection_v3.reward.continue_game",
                   side_effect=AssertionError("foul should stop before search")):
            foul = grade_response(json.dumps(foul_shot), state)
        clean = grade_response(json.dumps(witness), state)
        self.assertTrue(foul.first_event["foul"])
        self.assertEqual(foul.kind, "first_shot_foul")
        self.assertEqual(foul.reward, 0.0)
        self.assertIsNone(foul.continuation_outcome)
        self.assertIsNone(foul.winner)
        self.assertEqual(foul.followup_shots, 0)
        self.assertFalse(clean.first_event["foul"])
        self.assertGreater(clean.reward, foul.reward)

        native = FakeClient(json.dumps(foul_shot))
        with patch("diverse_collection_v3.harness.Client", return_value=native):
            run(10, "test")
        self.assertEqual(native.endings, [("tid-local", "ENV_DONE")])
        self.assertEqual(native.rewards[0]["value"], 0.0)
        explanation = json.loads(native.rewards[0]["explanation"])
        self.assertEqual(explanation["kind"], "first_shot_foul")
        self.assertIsNone(explanation["continuation_outcome"])
        self.assertIsNone(explanation["winner"])
        self.assertEqual(explanation["followup_shots"], 0)

    def test_full_v3_action_fields_still_parse(self) -> None:
        break_state = load_state(0, "train")
        break_shot = parse_shot(json.dumps({
            "intent": "break", "angle_deg": 457.25, "power": .8,
            "side_spin": .25, "top_spin": -.3, "elevation_deg": 8,
            "cue_x": TABLE.w / 2, "cue_y": TABLE.l * .19,
        }), break_state)
        self.assertEqual(break_shot.action.side_spin, .25)
        self.assertEqual(break_shot.action.top_spin, -.3)
        self.assertEqual(break_shot.action.elevation_deg, 8)
        self.assertIsNotNone(break_shot.action.cue_x)
        regular = load_state(2, "train")
        target = sorted(legal_targets(regular), key=int)[0]
        for intent, call in (("safety", {}),
                             ("pot", {"call_ball": target,
                                      "call_pocket": "lb"})):
            parsed = parse_shot(json.dumps({
                "intent": intent, "angle_deg": -132.5, "power": .55,
                "side_spin": -.2, "top_spin": .35, "elevation_deg": 4,
                **call,
            }), regular)
            self.assertEqual(parsed.action.side_spin, -.2)
            self.assertEqual(parsed.action.top_spin, .35)
            self.assertEqual(parsed.action.elevation_deg, 4)

    def test_repeated_spec_preserves_source_state_ids_and_split(self) -> None:
        spec = build_spec(train_count=18, test_count=6, repeats=8)
        self.assertEqual(len(spec.tasks), 192)
        self.assertEqual(len({task.name for task in spec.tasks}), 192)
        self.assertEqual(Counter(task.split for task in spec.tasks),
                         {"train": 144, "test": 48})
        self.assertEqual((count("train"), count("test")), (36, 12))
        for split, n in (("train", 18), ("test", 6)):
            for task_id in range(n):
                names = [task_spec(task_id, split, repeat_index=i).name
                         for i in range(8)]
                self.assertEqual(len(set(names)), 8)
                state = load_state(task_id, split)
                self.assertIn(f"scenario-{state['scenario']}",
                              task_spec(task_id, split).tags)
        for kwargs in ({"train_count": 17}, {"test_count": 5}, {"repeats": 0},
                       {"repeats": 33}):
            with self.assertRaises(ValueError):
                build_spec(**kwargs)

    def test_staged_runtime_is_importable_and_contains_no_witness_shots(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-hybrid-spec-test-") as folder:
            root = stage_runtime(folder)
            self.assertFalse(list(root.rglob("selection_witnesses.json")))
            self.assertFalse((root / "diverse_collection_v3" / "offline_report.json").exists())
            self.assertEqual((root / "diverse_collection_v3" / "reward.py").read_bytes(),
                             (Path(__file__).resolve().parents[1] /
                              "diverse_collection_v3" / "reward.py").read_bytes())
            env = {**os.environ, "PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                   "NUMBA_CPU_NAME": "generic"}
            script = (
                "from diverse_collection_v1.dataset import load_state; "
                "from diverse_collection_v3.harness import run; "
                "from diverse_collection_v3.spec import build_spec; "
                "from prompt_v13 import observation; "
                "from decision_v10.harness import game_from_state; "
                "s=load_state(1,'test'); "
                "print(len(build_spec(train_count=3,test_count=3,repeats=2).tasks), "
                "len(observation(game_from_state(s),s['shot_index'])))"
            )
            result = subprocess.run([sys.executable, "-c", script], cwd=root,
                                    env=env, text=True, capture_output=True,
                                    check=True, timeout=60)
            self.assertTrue(result.stdout.strip().startswith("12 "), result.stdout)

            # The image's frozen game/engine must produce the same guarded
            # outcome as the local v3 reward for all six split/scenario cells.
            witnesses = json.loads(WITNESS_PATH.read_text())
            by_state = {(row["split"], row["state_sha256"]): row for row in witnesses}
            cases = []
            for split in ("train", "test"):
                for task_id, scenario in enumerate(("break", "safety", "position")):
                    state = load_state(task_id, split)
                    self.assertEqual(state["scenario"], scenario)
                    shot = ({"intent": "break", "angle_deg": 90, "power": .92,
                             "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                             "cue_x": TABLE.w / 2, "cue_y": TABLE.l * .19}
                            if scenario == "break" else
                            by_state[(split, state["state_sha256"])]["shot"])
                    cases.append({"split": split, "task_id": task_id, "shot": shot})
            grade_script = """
import json, sys
from diverse_collection_v1.dataset import load_state
from diverse_collection_v3.reward import grade_response
rows = []
for case in json.load(sys.stdin):
    grade = grade_response(json.dumps(case['shot']),
                           load_state(case['task_id'], case['split']))
    rows.append([case['split'], case['task_id'], grade.reward,
                 grade.winner, grade.followup_shots])
print(json.dumps(rows))
"""
            physical = subprocess.run([sys.executable, "-c", grade_script], cwd=root,
                                      env=env, input=json.dumps(cases), text=True,
                                      capture_output=True, check=True, timeout=120)
            self.assertEqual(json.loads(physical.stdout), [
                ["train", 0, .086059, 1, 15],
                ["train", 1, .079241, 0, 11],
                ["train", 2, .084736, 0, 3],
                ["test", 0, .086879, 1, 12],
                ["test", 1, .952982, 1, 3],
                ["test", 2, .96908, 0, 2],
            ])

    def test_six_physical_native_replays_with_exact_public_prompt(self) -> None:
        witnesses = json.loads(WITNESS_PATH.read_text())
        by_state = {(row["split"], row["state_sha256"]): row for row in witnesses}
        for split in ("train", "test"):
            for scenario in ("break", "safety", "position"):
                with self.subTest(split=split, scenario=scenario):
                    state = next(load_state(i, split) for i in range(count(split))
                                 if load_state(i, split)["scenario"] == scenario)
                    if scenario == "break":
                        shot = {"intent": "break", "angle_deg": 90, "power": .92,
                                "side_spin": 0, "top_spin": 0, "elevation_deg": 0,
                                "cue_x": TABLE.w / 2, "cue_y": TABLE.l * .19}
                    else:
                        shot = by_state[(split, state["state_sha256"])]["shot"]
                    fake = FakeClient(json.dumps(shot))
                    with patch("diverse_collection_v3.harness.Client", return_value=fake):
                        run(state["id"], split, repeat_index=7)
                    self.assertEqual(len(fake.requests), 1)
                    self.assertEqual(fake.requests[0]["model"], "policy")
                    self.assertEqual(fake.requests[0]["x_trajectory_id"], "tid-local")
                    prompt = fake.requests[0]["messages"][1]["content"]
                    self.assertEqual(prompt, observation(game_from_state(state),
                                                         state["shot_index"]))
                    self.assertNotIn(state["state_sha256"], prompt)
                    self.assertNotIn("selection_witnesses", prompt)
                    self.assertEqual(fake.endings, [("tid-local", "ENV_DONE")])
                    self.assertEqual(len(fake.rewards), 1)
                    reward = fake.rewards[0]
                    self.assertEqual(reward["name"], REWARD_NAME)
                    self.assertTrue(0 <= reward["value"] <= 1)
                    details = json.loads(reward["explanation"])
                    self.assertEqual(details["repeat_index"], 7)
                    self.assertEqual(details["state_sha256"], state["state_sha256"])
                    self.assertTrue(details["schema_valid"])
                    self.assertIsNotNone(details["winner"])
                    self.assertEqual(details["reward"], reward["value"])

    def test_invalid_cutoff_and_infrastructure_error_are_distinct(self) -> None:
        invalid = FakeClient('{"intent":"safety"}')
        with patch("diverse_collection_v3.harness.Client", return_value=invalid):
            run(1, "train")
        self.assertEqual(invalid.endings, [("tid-local", "ENV_DONE")])
        self.assertEqual(invalid.rewards[0]["value"], 0)
        self.assertEqual(json.loads(invalid.rewards[0]["explanation"])["kind"],
                         "invalid_action")

        cutoff = FakeClient("{", "length")
        with patch("diverse_collection_v3.harness.Client", return_value=cutoff):
            run(1, "train")
        self.assertEqual(cutoff.endings, [("tid-local", "TRUNCATION")])
        self.assertEqual(cutoff.rewards, [])

        error = FakeClient('{"intent":"safety"}')
        with (patch("diverse_collection_v3.harness.Client", return_value=error),
              patch("diverse_collection_v3.harness.grade_response",
                    side_effect=RuntimeError("continuation cap"))):
            with self.assertRaisesRegex(RuntimeError, "continuation cap"):
                run(1, "train")
        self.assertEqual(error.endings, [("tid-local", "ERROR")])
        self.assertEqual(error.rewards, [])


if __name__ == "__main__":
    unittest.main()
