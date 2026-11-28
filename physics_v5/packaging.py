"""Stage only the frozen v4 data and code needed for the v5 cloud spec."""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "physics_v5" / "Dockerfile", destination / "Dockerfile")
    files = {
        "physics_v5": ("__init__.py", "harness.py", "planner.py", "prompt.py"),
        "physics_v4": ("__init__.py", "tasks.py", "tasks.jsonl", "tasks.index.json"),
        "physics_v3": ("__init__.py", "harness.py", "planner.py", "prompt.py",
                       "reward.py", "schema.py", "tasks.py"),
        "physics_v2": ("engine.py", "generate.py"),
        "play": ("server.py",),
    }
    for package, names in files.items():
        target = destination / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
        if not (target / "__init__.py").exists():
            (target / "__init__.py").write_text(f'"""Staged {package} package."""\n')
    return destination
