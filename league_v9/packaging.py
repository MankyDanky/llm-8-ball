"""Stage the strategic league on the immutable v8 guarded physics runtime."""

from __future__ import annotations

import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_v8_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v8_runtime(destination)
    shutil.rmtree(root / "league_v8")
    target = root / "league_v9"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "reward.py"):
        shutil.copy2(ROOT / "league_v9" / name, target / name)
    # Reuse the already audited successor direct-pot proxy. It requires the
    # v3 one-shot grader module but calls no additional simulator transition.
    for package, names in {
        "physics_v6": ("__init__.py", "reward.py"),
        "physics_v3": ("reward.py",),
    }.items():
        location = root / package
        location.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, location / name)
    shutil.copy2(ROOT / "league_v9" / "Dockerfile", root / "Dockerfile")
    return root
