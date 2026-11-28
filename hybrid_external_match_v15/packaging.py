"""Stage the frozen independent match on the v14 guarded playable runtime."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime

from hybrid_external_match_v15.openings import audit_prior_openings, verify_openings


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    if len(verify_openings()) != 12:
        raise ValueError("Wrong independent opening count")
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    files = {
        "play": ("server.py", "rack.py"),
        "physics_v3": ("reward.py",),
        "physics_v6": ("__init__.py", "reward.py"),
        "prompt_v13": ("__init__.py", "advisory.py"),
        "prompt_v14": ("__init__.py", "advisory.py"),
        "hybrid_checkpoint_gate_v13": ("__init__.py", "openings.py"),
        "hybrid_external_match_v15": (
            "__init__.py", "openings.py", "openings.jsonl", "harness.py", "spec.py"),
    }
    for package, names in files.items():
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    shutil.copy2(ROOT / "hybrid_external_match_v15" / "Dockerfile",
                 root / "Dockerfile")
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
