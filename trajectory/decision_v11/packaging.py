"""Stage v11 on the v10 pilot dataset and verified v8 guarded physics."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v10.packaging import stage_runtime as stage_v10_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Create a self-contained build context without uploading anything."""
    root = stage_v10_runtime(destination)
    target = root / "decision_v11"
    target.mkdir()
    for name in ("__init__.py", "constants.py", "harness.py", "opponent.py", "spec.py"):
        shutil.copy2(ROOT / "decision_v11" / name, target / name)
    shutil.copy2(ROOT / "decision_v11" / "Dockerfile", root / "Dockerfile")
    return root
