"""Offline plan for pilot step-10 versus the actual port-8767 bot policy.

This file only validates local fixtures and packaged runtimes. It has no cloud
submission commands. A later paid launcher must verify the current wallet,
the candidate checkpoint, native diagnostics, and each prior stage's bill.
"""

from __future__ import annotations

import json
import tempfile

from hybrid_live_protocol_gate_v17.harness import (
    CANDIDATE_CHECKPOINT_ID, MAX_TOKENS, STEP49_CHECKPOINT_ID,
    STEP49_DEPLOYMENT_ID,
)
from hybrid_live_protocol_gate_v17.openings import (
    EXPECTED_SHA256, audit_prior_openings, game_identities,
)
from hybrid_live_protocol_gate_v17.packaging import runtime_digest, stage_runtime
from hybrid_live_protocol_gate_v17.spec import OPTIONS, SPEC_NAME, build_spec


EXPECTED_RUNTIME = {
    "dev": "d566fa60622c9acb3ee01a4996566fb85c99cca601cbe1a8cb2c73695a371194",
    "confirm": "5a7e7335537d04568b6e72d294113daeca3151cd88ed1894ccd5ce4fa02bb645",
}
# Conservative planning holds copied from the unspent v16 gate envelope. The
# 4096-token per-turn limit matches the browser, while actual output use may
# differ. A two-seat diagnostic and completed 16-game development bill must
# be checked before paying for 200 confirmation games.
STAGE_CAPS_CREDITS = {
    "diagnostics": 2, "upload_dev": 2, "development_16_games": 5,
    "upload_confirm": 2, "confirmation_200_games": 55,
}


def plan() -> dict:
    audited_prior = audit_prior_openings()
    runtimes = {}
    games = {}
    for stage in SPEC_NAME:
        with tempfile.TemporaryDirectory(prefix=f"pool-live-v17-{stage}-") as folder:
            digest = runtime_digest(stage_runtime(folder, stage=stage))
        if digest != EXPECTED_RUNTIME[stage]:
            raise RuntimeError(f"{stage} packaged runtime changed: {digest}")
        count = len(game_identities(stage))
        if len(build_spec(stage).tasks) != count:
            raise RuntimeError(f"{stage} spec is missing paired games")
        runtimes[stage], games[stage] = digest, count
    if OPTIONS["max_output_tokens_per_turn"] != MAX_TOKENS:
        raise RuntimeError("Managed actor does not match the live token cap")
    return {
        "status": "offline_only_no_cloud_resources",
        "candidate_checkpoint_id": CANDIDATE_CHECKPOINT_ID,
        "fixed_checkpoint_id": STEP49_CHECKPOINT_ID,
        "fixed_live_deployment_id": STEP49_DEPLOYMENT_ID,
        "candidate_prompt": "prompt-v14",
        "fixed_prompt": "league-v4",
        "shared_system_prompt": "physics_v3.prompt.SYSTEM_PROMPT",
        "shared_shot_controls": "v3_full_control",
        "shared_physics": "guarded_playable_pooltool",
        "options": OPTIONS,
        "games": games,
        "opening_sha256": EXPECTED_SHA256,
        "runtime_sha256": runtimes,
        "prior_openings_checked": audited_prior,
        "stage_caps_credits": STAGE_CAPS_CREDITS,
        "maximum_planning_hold_credits": sum(STAGE_CAPS_CREDITS.values()),
        "provider_dollar_auto_stop": False,
        "requires_fresh_wallet_and_billed_development_before_confirmation": True,
        "confirmation_rule": (
            "candidate score >=55%; paired-rack 95% lower bound >50%; "
            "each seat and cohort >=50%; candidate invalid shots <= fixed; "
            "candidate foul rate <= fixed; at most four shot-limit draws"
        ),
    }


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2, sort_keys=True))
