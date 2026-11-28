"""Stage the v8 league with the guarded Pooltool resolver in a private context."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v6.packaging import stage_runtime as stage_v6_runtime
from physics_v8.packaging import patch_staged_runtime


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "league_v8" / "frozen"
FROZEN_SOURCE_SHA256 = {
    "play/server.py": "1406ccccc3c77b1ee72b70735e79472d16150610d7d3459ed2d4bb211c231e79",
    "physics_v2/engine.py": "4c5baba7d1bbe5a4a78ec40d1300c2576d84dfa433c26870bb3a4a53a2432889",
}


def stage_runtime(destination: str | Path) -> Path:
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Runtime destination must be empty")
    root = stage_v6_runtime(destination)
    # The uploaded v8 spec contains these exact pre-inference-edit bytes. The
    # live playable server may evolve, but later launcher calls must rebuild
    # the same runtime digest to find the already uploaded spec.
    for relative, expected_sha256 in FROZEN_SOURCE_SHA256.items():
        source = FROZEN / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha256:
            raise RuntimeError(f"Frozen v8 source changed: {relative}")
        shutil.copy2(source, root / relative)
    shutil.rmtree(root / "league_v6")
    target = root / "league_v8"
    target.mkdir()
    for name in ("__init__.py", "harness.py"):
        shutil.copy2(ROOT / "league_v8" / name, target / name)
    shutil.copy2(ROOT / "league_v8" / "Dockerfile", root / "Dockerfile")
    return patch_staged_runtime(root,
                                expected_original=FROZEN / "physics_v2" / "engine.py")
