"""Stage the v18 screen image with pinned public tables and live prompt code."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from diverse_collection_v5.packaging import stage_runtime as stage_v5_runtime
from diverse_collection_v18_signal.manifest import manifest


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    manifest()
    root = stage_v5_runtime(destination)
    package = root / "diverse_collection_v18_signal"
    package.mkdir(exist_ok=True)
    for name in ("__init__.py", "manifest.py", "manifest.json", "protocol.py",
                 "spec.py", "harness.py"):
        shutil.copy2(ROOT / "diverse_collection_v18_signal" / name, package / name)
    # The exact browser observation method is on the current playable server.
    for relative in ("play/server.py", "play/rack.py"):
        shutil.copy2(ROOT / relative, root / relative)
    shutil.copy2(ROOT / "diverse_collection_v18_signal" / "Dockerfile",
                 root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness leaked into v18 actor runtime")
    return root


def runtime_digest(root: str | Path) -> str:
    digest = hashlib.sha256()
    for source in sorted(Path(root).rglob("*")):
        if source.is_file():
            digest.update(source.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(source.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()
