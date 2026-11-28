"""Stage seeded runtime on top of the already audited v5 public source."""

from __future__ import annotations

import shutil
from pathlib import Path

from diverse_collection_v5.packaging import stage_runtime as stage_v5_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v5_runtime(destination)
    target = root / "diverse_collection_v5_seeded"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "prompt.py", "spec.py", "harness.py"):
        shutil.copy2(ROOT / "diverse_collection_v5_seeded" / name, target / name)
    shutil.copy2(ROOT / "diverse_collection_v5_seeded" / "Dockerfile", root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private v1 selection witness leaked into seeded runtime")
    return root
