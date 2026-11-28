"""Stage the self-contained guarded promotion runtime without uploading it."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_probe_game_gate_v14.openings import audit_prior_openings, verify_openings
from decision_probe_v2_train.packaging import stage_runtime as stage_train_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    verify_openings()
    audit_prior_openings()
    root = stage_train_runtime(destination)
    target = root / "decision_probe_game_gate_v14"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "openings.py", "spec.py",
                 "post_break.jsonl", "varied_break.jsonl"):
        shutil.copy2(ROOT / "decision_probe_game_gate_v14" / name,
                     target / name)
    shutil.copy2(ROOT / "decision_probe_game_gate_v14" / "Dockerfile",
                 root / "Dockerfile")
    shutil.copy2(ROOT / "decision_probe_game_gate_v14" / ".dockerignore",
                 root / ".dockerignore")
    return root
