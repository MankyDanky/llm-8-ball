"""Stage one self-contained guarded training runtime without cloud access."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v11.packaging import stage_runtime as stage_v11_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v11_runtime(destination)
    probe = root / "decision_v12"
    probe.mkdir()
    for name in ("__init__.py", "probe.py"):
        shutil.copy2(ROOT / "decision_v12" / name, probe / name)
    target = root / "decision_probe_v2_train"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "spec.py", "audit.py"):
        shutil.copy2(ROOT / "decision_probe_v2_train" / name, target / name)
    shutil.copy2(ROOT / "decision_probe_v2_train" / "Dockerfile", root / "Dockerfile")
    shutil.copy2(ROOT / "decision_probe_v2_train" / ".dockerignore", root / ".dockerignore")
    return root
