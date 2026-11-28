"""Stage a self-contained v4 post-break runtime without private witnesses."""

from __future__ import annotations

import shutil
from pathlib import Path

from diverse_collection_v3.packaging import stage_runtime as stage_v3_runtime
from diverse_collection_v4.selection import selected_ids, selected_state


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Verify all 32 frozen identities, then stage the v3 scorer and v14 prompt."""
    for split in ("train", "test"):
        for task_id in selected_ids(split):
            selected_state(task_id, split)
    root = stage_v3_runtime(destination)
    for package, names in {
        "diverse_collection_v4": ("__init__.py", "selection.json", "selection.py",
                                  "spec.py", "harness.py"),
        "prompt_v14": ("__init__.py", "advisory.py"),
    }.items():
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    shutil.copy2(ROOT / "diverse_collection_v4" / "Dockerfile", root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness actions leaked into actor runtime")
    return root
