"""Offline contract checks for private-search full-game training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from decision_v10.dataset import load_pilot_state, pilot_selection
from decision_v10.harness import game_from_state
from decision_v10.opponent import GuardedSearchOpponent
from league_v4.harness import observation
from physics_v3.prompt import SYSTEM_PROMPT
from search_guided_v1.harness import _policy_reply, play_game
from search_guided_v1.packaging import stage_runtime
from search_guided_v1.spec import build_spec
from search_teacher_gate_v1.openings import verify_openings


class SearchGuidedV1Tests(unittest.TestCase):
    def test_manifest_uses_frozen_disjoint_source(self) -> None:
        train = build_spec(purpose="train")
        heldout = build_spec(purpose="eval")
        self.assertEqual((len(train.tasks), len(heldout.tasks)), (765, 825))
        self.assertEqual([t.name for t in train.tasks if t.split == "test"],
                         [f"private-search24-v1-test-{i:06d}" for i in range(15)])
        self.assertEqual({t.name for t in heldout.tasks if t.split == "test"} -
                         {t.name for t in train.tasks if t.split == "test"},
                         {f"private-search24-v1-test-{i:06d}" for i in range(15, 75)})
        selection = pilot_selection()
        self.assertFalse(set(selection["train"]) & set(selection["test"]))
        independent = [load_pilot_state(i, "test") for i in range(15, 75)]
        exploratory = [load_pilot_state(i, "test") for i in range(15)]
        self.assertEqual(len({row["state_sha256"] for row in independent}), 60)
        self.assertFalse({row["state_sha256"] for row in independent} &
                         {row["state_sha256"] for row in exploratory})
        teacher_openings = verify_openings()
        self.assertFalse({row["rack_seed"] for row in independent} &
                         {row["seed"] for row in teacher_openings.values()})

    def test_managed_actor_prompt_is_exact_playable_prompt(self) -> None:
        state = load_pilot_state(1, "test")
        game = game_from_state(state)
        seen: dict = {}

        class FakeChat:
            def create(self, **kwargs):
                seen.update(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"intent":"safety"}'))],
                    usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeChat()))
        _policy_reply(client, "tid", game, state["shot_index"])
        self.assertEqual(seen["model"], "policy")
        self.assertEqual(seen["x_trajectory_id"], "tid")
        self.assertEqual(seen["messages"], [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": observation(game, state["shot_index"])},
        ])
        self.assertNotIn("search24", seen["messages"][1]["content"].lower())

    def test_invalid_actor_shot_is_native_loss(self) -> None:
        state = load_pilot_state(0, "test")
        score, row = play_game(state, lambda game, shot: ("{}", None))
        self.assertEqual(score, 0.0)
        self.assertEqual(row["ending"], "invalid_actor_shot")
        self.assertEqual(row["winner"], 1 - state["turn"])
        self.assertEqual(row["shots"], 0)
        self.assertEqual(row["actor_calls"], 1)
        self.assertEqual(row["search_calls"], 0)

    def test_played_games_use_guarded_rules_and_both_groups(self) -> None:
        actor = GuardedSearchOpponent(8)
        for index in (0, 4, 10, 14):
            with self.subTest(index=index):
                state = load_pilot_state(index, "test")
                score, row = play_game(
                    state, lambda game, shot: (actor(game.task()), None))
                self.assertEqual(score, float(row["winner"] == state["turn"]))
                self.assertEqual(row["ending"], "eight_ball")
                self.assertEqual(row["shots"], len(row["history"]))
                self.assertGreater(row["shots"], 0)
                self.assertEqual(row["actor_calls"] + row["search_calls"],
                                 row["shots"])
                self.assertEqual(row["history"][-1]["winner_after"],
                                 row["winner"])
                self.assertIn(row["groups"], (
                    ["open", "open"], ["solids", "stripes"],
                    ["stripes", "solids"]))

    def test_staged_runtime_imports_and_plays_independently(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pool-private-search-test-") as folder:
            root = stage_runtime(folder)
            self.assertTrue((root / ".dockerignore").is_file())
            code = (
                "import json\n"
                "from decision_v10.dataset import load_pilot_state\n"
                "from decision_v10.opponent import GuardedSearchOpponent\n"
                "from search_guided_v1.harness import play_game\n"
                "s=load_pilot_state(14,'test')\n"
                "p=GuardedSearchOpponent(8)\n"
                "v,r=play_game(s,lambda g,n:(p(g.task()),None))\n"
                "print(json.dumps({'score':v,'ending':r['ending'],'shots':r['shots']}))\n"
            )
            env = os.environ | {
                "PYTHONPATH": f"{root}:{root / 'physics_v2'}",
                "NUMBA_CPU_NAME": "generic",
                "NUMBA_CACHE_DIR": str(root / ".numba-cache"),
            }
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=root, env=env,
                text=True, capture_output=True, timeout=90, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["ending"], "eight_ball")
            self.assertGreater(payload["shots"], 0)


if __name__ == "__main__":
    unittest.main()
