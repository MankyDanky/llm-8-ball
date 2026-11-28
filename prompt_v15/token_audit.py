"""Measure v14/v15 message-body tokens with one local tokenizer.

This is an offline serialization proxy. It is not a managed model evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from decision_v10.dataset import load_pilot_state
from decision_v10.harness import game_from_state
from physics_v3.prompt import SYSTEM_PROMPT as V14_SYSTEM
from prompt_v14 import observation as v14_observation
from prompt_v15 import SYSTEM_PROMPT as V15_SYSTEM
from prompt_v15 import observation as v15_observation


def run(tokenizer_path: Path) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def count(system: str, user: str) -> int:
        # One delimiter for both candidates; chat-template overhead is omitted.
        return len(tokenizer.encode(system + "\n" + user,
                                    add_special_tokens=False).ids)

    rows = []
    for index in range(75):
        state = load_pilot_state(index, "test")
        game = game_from_state(state)
        before = count(V14_SYSTEM, v14_observation(
            game, state["shot_index"], max_simulations=0))
        after = count(V15_SYSTEM, v15_observation(
            game, state["shot_index"], max_simulations=0))
        rows.append({"id": index, "scenario": state["scenario"],
                     "v14": before, "v15": after, "saving": before - after})

    with_advice = []
    for index in (1, 9, 13):
        state = load_pilot_state(index, "test")
        game = game_from_state(state)
        before = count(V14_SYSTEM, v14_observation(game, state["shot_index"]))
        after = count(V15_SYSTEM, v15_observation(game, state["shot_index"]))
        with_advice.append({"id": index, "scenario": state["scenario"],
                            "v14": before, "v15": after,
                            "saving": before - after})

    return {
        "tokenizer_path": str(tokenizer_path),
        "method": "system and user bodies joined by one newline; no chat template",
        "without_advice": {
            "count": len(rows),
            "v14_total": sum(row["v14"] for row in rows),
            "v15_total": sum(row["v15"] for row in rows),
            "mean_saving": sum(row["saving"] for row in rows) / len(rows),
            "min_saving": min(row["saving"] for row in rows),
            "max_saving": max(row["saving"] for row in rows),
            "rows": rows,
        },
        "with_advice": with_advice,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.tokenizer_path), indent=2))
