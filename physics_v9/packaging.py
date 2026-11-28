"""Stage the proven v6 strategic-shot task with the v8 cushion guard."""

from __future__ import annotations

from pathlib import Path

from physics_v6.packaging import stage_runtime as stage_v6_runtime
from physics_v8.packaging import patch_staged_runtime


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v6_runtime(destination)
    patch_staged_runtime(root)
    return root
