"""Stage the pinned v5 image with public tables and no private witness shots."""

from __future__ import annotations

import shutil
from pathlib import Path

from diverse_collection_v4.packaging import stage_runtime as stage_v4_runtime
from diverse_collection_v5.selection import make_selection, selection


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    if make_selection() != selection():
        raise ValueError("Frozen v5 task selection differs from its pinned sources")
    root = stage_v4_runtime(destination)
    target = root / "diverse_collection_v5"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "selection.py", "selection.json",
                 "reward.py", "harness.py", "spec.py"):
        shutil.copy2(ROOT / "diverse_collection_v5" / name, target / name)
    for package, names in {
        "physics_v6": ("tasks.py", "tasks.jsonl", "tasks.index.json", "rack.py"),
        "physics_v3": ("tasks.py",),
    }.items():
        for name in names:
            shutil.copy2(ROOT / package / name, root / package / name)
    shutil.copy2(ROOT / "diverse_collection_v5" / "Dockerfile", root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness actions leaked into v5 runtime")
    return root
