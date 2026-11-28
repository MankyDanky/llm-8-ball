"""Build a separate runtime over the already frozen search-guided physics."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v11_run import runtime_digest
from search_guided_hard_v1.dataset import audit_holdouts
from search_guided_v1.packaging import stage_runtime as stage_parent_runtime


ROOT = Path(__file__).resolve().parents[1]
FROZEN_PARENT_RUNTIME_SHA256 = "d4e081512a8d2bcb05d939540ea873327988d3490be659f5c8a9a5f885152fc9"


def stage_runtime(destination: str | Path) -> Path:
    audit_holdouts()
    root = stage_parent_runtime(destination)
    if runtime_digest(root) != FROZEN_PARENT_RUNTIME_SHA256:
        raise RuntimeError("The guarded playable parent runtime changed")
    target = root / "search_guided_hard_v1"
    target.mkdir()
    for name in ("__init__.py", "dataset.py", "selection.json", "spec.py",
                 "harness.py"):
        shutil.copy2(ROOT / "search_guided_hard_v1" / name, target / name)
    shutil.copy2(ROOT / "search_guided_hard_v1" / "Dockerfile",
                 root / "Dockerfile")
    return root
