"""Stage v18 mining code with the pinned v5 physical scorer."""

from __future__ import annotations

import shutil
from pathlib import Path

from diverse_collection_v5.packaging import stage_runtime as stage_v5_runtime
from diverse_collection_v18_mining.selection import verify_manifest


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    verify_manifest()
    root = stage_v5_runtime(destination)
    target = root / "diverse_collection_v18_mining"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "selection.py", "manifest.json",
                 "protocol.py", "spec.py", "harness.py"):
        shutil.copy2(ROOT / "diverse_collection_v18_mining" / name,
                     target / name)
    # The v5 base image predates the browser's exact observation method. The
    # mining prompt calls Game.bot_user_prompt, so stage the same current game
    # source as the v18 decisive signal package.
    for relative in ("play/server.py", "play/rack.py"):
        shutil.copy2(ROOT / relative, root / relative)
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness actions leaked into mining runtime")
    return root
