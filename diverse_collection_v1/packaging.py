"""Create a self-contained, witness-free Trajectory build context locally."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v10.packaging import stage_runtime as stage_v10_runtime
from diverse_collection_v1.dataset import _rows, verify_exclusions


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Verify frozen source exclusions, then stage only actor-visible code/data."""
    _rows()
    verify_exclusions()
    root = stage_v10_runtime(destination)
    target = root / "diverse_collection_v1"
    target.mkdir()
    for name in ("__init__.py", "dataset.py", "harness.py", "reward.py",
                 "spec.py", "tasks.jsonl", "manifest.json"):
        shutil.copy2(ROOT / "diverse_collection_v1" / name, target / name)
    for package, names in {
        "physics_v3": ("reward.py",),
        "physics_v6": ("__init__.py", "reward.py"),
    }.items():
        folder = root / package
        folder.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, folder / name)
    shutil.copy2(ROOT / "diverse_collection_v1" / "Dockerfile", root / "Dockerfile")
    if (target / "selection_witnesses.json").exists():
        raise AssertionError("Private witness shots leaked into actor runtime")
    return root
