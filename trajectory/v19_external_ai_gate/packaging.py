"""Package one sealed external cohort into the guarded playable runtime."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime
from v19_external_ai_gate.openings import audit_prior_openings, path


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path, *, stage: str) -> Path:
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    files = {
        "play": ("server.py", "rack.py"),
        "physics_v3": ("reward.py",),
        "physics_v6": ("__init__.py", "reward.py"),
        "prompt_v13": ("__init__.py", "advisory.py"),
        "prompt_v14": ("__init__.py", "advisory.py"),
        "v19_external_ai_gate": ("__init__.py", "openings.py", "harness.py", "spec.py"),
    }
    for package, names in files.items():
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    source = path(stage)
    shutil.copy2(source, root / "v19_external_ai_gate" / source.name)
    other = "confirm" if stage == "dev" else "dev"
    if (root / "v19_external_ai_gate" / path(other).name).exists():
        raise AssertionError("Other external match cohort leaked into runtime")
    shutil.copy2(ROOT / "v19_external_ai_gate" / "Dockerfile", root / "Dockerfile")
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
