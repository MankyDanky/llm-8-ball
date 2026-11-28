"""Stage one immutable runtime context for both v7 prompt-gate specs."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Copy the frozen game sources locally; create no remote resources."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Runtime destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "league_v7" / "Dockerfile", destination / "Dockerfile")
    files = {
        "league_v7": ("__init__.py", "harness.py"),
        "league_v4": ("__init__.py", "harness.py", "opponents.py",
                      "openings.py", "openings.jsonl"),
        "physics_v7": ("__init__.py", "prompt.py", "planner.py"),
        "physics_v3": ("__init__.py", "prompt.py", "planner.py", "schema.py"),
        "physics_v2": ("engine.py", "generate.py"),
        "play": ("server.py",),
    }
    for package, names in files.items():
        target = destination / package
        target.mkdir(exist_ok=True)
        for name in names:
            source_root = (ROOT / "match_cloud_v5" if package in
                           {"physics_v3", "physics_v2", "play"} else ROOT)
            shutil.copy2(source_root / package / name, target / name)
        if not (target / "__init__.py").exists():
            (target / "__init__.py").write_text(f'"""Staged {package} package."""\n')
    return destination


def runtime_digest(directory: str | Path) -> str:
    """Hash context file names and bytes so paired specs can verify parity."""
    directory = Path(directory)
    digest = hashlib.sha256()
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        relative = path.relative_to(directory).as_posix().encode()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()
