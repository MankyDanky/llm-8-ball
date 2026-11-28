"""The pilot uses the already pinned calibration runtime byte for byte."""

from __future__ import annotations

from pathlib import Path

from search_guided_v1.packaging import stage_runtime as stage_search_runtime


def stage_runtime(destination: str | Path) -> Path:
    return stage_search_runtime(destination)
