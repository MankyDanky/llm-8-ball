"""Stage the private-teacher pilot on the existing guarded v10 runtime."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v10.packaging import stage_runtime as stage_v10_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v10_runtime(destination)
    target = root / "search_guided_v1"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "spec.py",
                 "calibration_harness.py", "calibration_spec.py"):
        shutil.copy2(ROOT / "search_guided_v1" / name, target / name)
    shutil.copy2(ROOT / "search_guided_v1" / "Dockerfile", root / "Dockerfile")
    shutil.copy2(ROOT / "search_guided_v1" / ".dockerignore",
                 root / ".dockerignore")
    return root
