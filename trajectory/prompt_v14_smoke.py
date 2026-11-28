"""Bounded same-checkpoint deployment smoke for the local v14 advice order.

Temperature-1: 30 replies on four train and one held-out position state.
Temperature-1.5: 24 replies on two train and one held-out position state.
This is an action-support probe, not a training job or a game-win evaluation.
The 0.1-credit planning allowance is not a provider-side spending stop.
"""

from __future__ import annotations

import json
import argparse
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from decision_v10.harness import game_from_state
from decision_v11_run import ORG, SOURCE_CHECKPOINT_ID, checked_client
from diverse_collection_v1.dataset import load_state
from diverse_collection_v2.reward import grade_response
from diverse_collection_v3_pilot import budget_gate, require
from physics_v3.prompt import SYSTEM_PROMPT
from prompt_v14 import observation


ROOT = Path(__file__).resolve().parent
DEPLOYMENT_ID = "dpy_03a842c9aa154fc48ab6e6334adb1896"
SETUPS = {
    1.0: (ROOT / ".trajectory-prompt-v14-smoke-state.json",
          (("train", 5), ("train", 11), ("train", 14),
           ("train", 17), ("test", 2)), 6, Decimal("0.12")),
    1.5: (ROOT / ".trajectory-prompt-v14-temp1p5-smoke-state.json",
          (("train", 14), ("train", 17), ("test", 2)), 8, Decimal("0.10")),
}


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=float, choices=tuple(SETUPS),
                        default=1.0)
    args = parser.parse_args()
    state_path, cases, repeats, allowance = SETUPS[args.temperature]
    _, quote = budget_gate("542.04", None, "sample", user_anchor=True)
    require(Decimal(quote["uncommitted_after_all_holds_credits"]) >= allowance,
            "Wallet anchor does not cover the bounded v14 smoke")
    client = checked_client()
    require(client.organizations.retrieve_current()["organization_key"] == ORG,
            "Wrong Trajectory organization")
    deployment = client.deployments.retrieve(DEPLOYMENT_ID)
    require(deployment.status == "DEPLOYED" and
            deployment.checkpoint_id == SOURCE_CHECKPOINT_ID,
            "Smoke deployment is not the playable step-49 checkpoint")
    saved = json.loads(state_path.read_text()) if state_path.is_file() else {
        "checkpoint_id": SOURCE_CHECKPOINT_ID,
        "deployment_id": DEPLOYMENT_ID,
        "temperature": args.temperature,
        "cases": {},
        "planning_allowance_credits": str(allowance),
        "provider_dollar_autostop": False,
    }
    require(saved["checkpoint_id"] == SOURCE_CHECKPOINT_ID and
            saved["deployment_id"] == DEPLOYMENT_ID and
            saved.get("temperature", 1.0) == args.temperature,
            "Smoke state belongs to another model")
    saved["planning_allowance_credits"] = str(allowance)
    if args.temperature == 1.0:
        saved["allowance_note"] = ("Raised from 0.1 to 0.12 after the first 18 replies "
                                   "to cover two further train states; 30 calls total")
    save(state_path, saved)
    for split, index in cases:
        state = load_state(index, split)
        require(state["scenario"] == "position", "Smoke state is not position")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content":
                     observation(game_from_state(state), state["shot_index"])}]
        for repeat in range(repeats):
            key = f"{split}-{index}-{repeat}"
            if key in saved["cases"]:
                require(saved["cases"][key].get("raw") is not None,
                        f"Ambiguous prior smoke request {key}; inspect before retry")
                continue
            tid = client.trajectories.create().tid
            saved["cases"][key] = {"trajectory_id": tid, "submitted": True}
            save(state_path, saved)
            completion = client.deployments.create_chat_completion(
                DEPLOYMENT_ID, model=deployment.test_model_slug,
                messages=messages, x_trajectory_id=tid,
                idempotency_key=str(uuid5(NAMESPACE_URL,
                                          f"{ORG}/{DEPLOYMENT_ID}/prompt-v14/"
                                          f"temp-{args.temperature}/{key}")),
                disable_thinking=True, temperature=args.temperature, top_p=1.0,
                max_tokens=1024)
            choice = completion.choices[0]
            raw = choice.message.content or ""
            saved["cases"][key].update(
                raw=raw, finish_reason=choice.finish_reason,
                split=split, state_index=index,
                state_sha256=state["state_sha256"])
            save(state_path, saved)
            client.trajectories.complete(tid, termination_reason="ENV_DONE")
            grade = grade_response(raw, state)
            saved["cases"][key]["tactical_grade"] = grade.summary()
            save(state_path, saved)
            print(key, grade.kind, "side_spin=",
                  json.loads(raw).get("side_spin") if grade.schema_valid else None,
                  flush=True)
    print(json.dumps({"state": str(state_path), "responses": len(saved["cases"]),
                      "checkpoint_id": SOURCE_CHECKPOINT_ID,
                      "planning_allowance_credits": str(allowance)}, indent=2))


if __name__ == "__main__":
    main()
