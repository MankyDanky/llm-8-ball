"""Stage both eval variants over the exact frozen guarded-v8 runtime."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_v8_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v8_runtime(destination)
    shutil.copy2(ROOT / "relative_aim_gate" / "Dockerfile", root / "Dockerfile")
    for package, names in {
        "relative_aim_gate": ("__init__.py", "harness.py"),
        "state_action_v9": ("__init__.py", "schema.py", "prompt.py"),
    }.items():
        target = root / package
        target.mkdir()
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    return root


def runtime_digest(root: str | Path) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
