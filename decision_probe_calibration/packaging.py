"""Stage the managed probe spec with the same guarded playable physics."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v12.packaging import stage_runtime as stage_v12_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v12_runtime(destination)
    target = root / "decision_probe_calibration"
    target.mkdir()
    for name in ("__init__.py", "audit.py", "harness.py", "spec.py"):
        shutil.copy2(ROOT / "decision_probe_calibration" / name, target / name)
    shutil.copy2(ROOT / "decision_probe_calibration" / "Dockerfile",
                 root / "Dockerfile")
    return root
