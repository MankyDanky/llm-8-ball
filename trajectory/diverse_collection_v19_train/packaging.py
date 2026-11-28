"""Stage a private-witness-free, exact-live v19 pilot image."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from diverse_collection_v18_signal.packaging import stage_runtime as stage_signal_runtime
from diverse_collection_v19_train.selection import manifest


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    manifest()
    root = stage_signal_runtime(destination)
    target = root / "diverse_collection_v19_train"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "selection.py", "manifest.json", "spec.py",
                 "exploratory_spec.py", "harness.py", "reward.py"):
        shutil.copy2(ROOT / "diverse_collection_v19_train" / name, target / name)
    alternate = root / "league_v4"
    alternate.mkdir(exist_ok=True)
    for name in ("__init__.py", "opponents.py"):
        shutil.copy2(ROOT / "league_v4" / name, alternate / name)
    shutil.copy2(ROOT / "diverse_collection_v19_train" / "Dockerfile",
                 root / "Dockerfile")
    if list(root.rglob("selection_witnesses.json")):
        raise AssertionError("Private witness leaked into v19 train image")
    return root


def runtime_digest(root: str | Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()
