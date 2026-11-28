"""Stage one v14 match cohort with guarded physics and frozen openings."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime

from hybrid_checkpoint_gate_v13.openings import audit_prior_openings, path


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path, *, stage: str) -> Path:
    """Package only the selected cohort; confirmation racks remain sealed."""
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    files = {
        "play": ("server.py", "rack.py"),
        "physics_v3": ("reward.py",),
        "physics_v6": ("__init__.py", "reward.py"),
        "prompt_v13": ("__init__.py", "advisory.py"),
        "prompt_v14": ("__init__.py", "advisory.py"),
        "hybrid_checkpoint_gate_v13": ("__init__.py", "openings.py"),
        "hybrid_checkpoint_gate_v14": (
            "__init__.py", "harness.py", "spec.py",
        ),
    }
    for package, names in files.items():
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    source = path(stage)
    shutil.copy2(source, root / "hybrid_checkpoint_gate_v13" / source.name)
    other = "confirm" if stage == "dev" else "dev"
    if (root / "hybrid_checkpoint_gate_v13" / path(other).name).exists():
        raise AssertionError("Other promotion cohort leaked into this runtime")
    shutil.copy2(ROOT / "hybrid_checkpoint_gate_v14" / "Dockerfile", root / "Dockerfile")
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
