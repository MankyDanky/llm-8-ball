"""Patch a private, staged v6 runtime to select the v8 physics candidate.

No source file in the workspace's live game, v6 spec, or Pooltool installation
is modified. The resulting directory can be used by a new versioned spec.
"""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENGINE_SHIM = '''"""V8-only staged compatibility shim for all existing game imports."""
from physics_v2._v8_original_engine import *  # noqa: F401,F403
from physics_v8.guard import score, simulate
'''


def patch_staged_runtime(destination: str | Path,
                         *, expected_original: str | Path | None = None) -> Path:
    """Install the guarded resolver into an already staged v6 runtime context."""
    destination = Path(destination)
    engine_path = destination / "physics_v2" / "engine.py"
    original_path = destination / "physics_v2" / "_v8_original_engine.py"
    reference = (Path(expected_original) if expected_original is not None
                 else ROOT / "physics_v2" / "engine.py")
    if not engine_path.is_file() or original_path.exists():
        raise ValueError("Expected an unmodified v6 runtime with physics_v2/engine.py")
    if not reference.is_file() or engine_path.read_bytes() != reference.read_bytes():
        raise ValueError("Staged v6 engine differs from the expected original; review before patching")
    shutil.copy2(engine_path, original_path)
    target = destination / "physics_v8"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "guard.py"):
        shutil.copy2(ROOT / "physics_v8" / name, target / name)
    engine_path.write_text(ENGINE_SHIM)
    return destination
