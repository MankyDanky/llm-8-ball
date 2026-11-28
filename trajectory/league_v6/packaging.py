"""Stage the exact source needed for the mixed-opponent cloud runtime."""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "league_v6" / "Dockerfile", destination / "Dockerfile")
    files = {
        "league_v6": ("__init__.py", "harness.py"),
        "league_v4": ("__init__.py", "harness.py", "opponents.py",
                      "openings.py", "openings.jsonl"),
        "physics_v3": ("__init__.py", "prompt.py", "planner.py", "schema.py"),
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
