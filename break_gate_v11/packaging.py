"""Stage the pinned guarded game plus the shared varied-rack generator."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from final_gate_v10.packaging import PINNED_SHA256
from league_v8.packaging import stage_runtime as stage_v8_runtime

from break_gate_v11.openings import audit_prior_openings, verify_openings


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    verify_openings()
    audit_prior_openings()
    root = stage_v8_runtime(destination)
    for relative, expected in PINNED_SHA256.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Guarded full-control source changed: {relative}")
    shutil.copy2(ROOT / "play" / "rack.py", root / "play" / "rack.py")
    target = root / "break_gate_v11"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "openings.py", "openings.jsonl"):
        shutil.copy2(ROOT / "break_gate_v11" / name, target / name)
    shutil.copy2(ROOT / "break_gate_v11" / "Dockerfile", root / "Dockerfile")
    return root
