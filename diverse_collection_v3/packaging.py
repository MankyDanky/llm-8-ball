"""Create a witness-free runtime context for the v3 hybrid Trajectory spec."""

from __future__ import annotations

import shutil
from pathlib import Path

from diverse_collection_v1.packaging import stage_runtime as stage_v1_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Stage a self-contained image without submitting it to Trajectory."""
    root = stage_v1_runtime(destination)
    for package, names in {
        "diverse_collection_v2": ("__init__.py", "reward.py"),
        "diverse_collection_v3": ("__init__.py", "reward.py", "harness.py", "spec.py"),
        "prompt_v13": ("__init__.py", "advisory.py"),
    }.items():
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    shutil.copy2(ROOT / "diverse_collection_v3" / "Dockerfile", root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness actions leaked into actor runtime")
    return root
