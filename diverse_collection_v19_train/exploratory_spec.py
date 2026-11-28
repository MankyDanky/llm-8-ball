"""Visible experimental identity for the dual-reward pilot after a failed gate."""

from __future__ import annotations

from trajectory import BenchmarkSpec

from diverse_collection_v19_train.spec import build_spec as base_spec


def build_spec(profile: str) -> BenchmarkSpec:
    base = base_spec(profile)
    return base.model_copy(update={
        "name": f"eight-ball-v19-EXPERIMENTAL-pilot20-{profile}-dual-reward",
        "description": base.description + (
            " EXPERIMENTAL research run: the independent third-policy "
            "development audit failed its frozen 20-percent reversal ceiling "
            "(3/12, 25 percent). The third policy lost 6/24 paired-rack games "
            "against the physics search8 reward policy, so this failure has "
            "limited skill relevance. No claim of stronger play or browser "
            "promotion follows from this training run. A held-out full-game "
            "comparison is required before model promotion."),
    })
