"""Stage the teacher match on the already verified guarded v8 game runtime."""

from __future__ import annotations

import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime
from search_teacher_gate_v1.openings import audit_prior_openings, verify_openings


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    verify_openings()
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    (root / "decision_v10").mkdir()
    for name in ("__init__.py", "opponent.py"):
        shutil.copy2(ROOT / "decision_v10" / name, root / "decision_v10" / name)
    target = root / "search_teacher_gate_v1"
    target.mkdir()
    for name in ("__init__.py", "harness.py", "openings.py",
                 "post_break.jsonl", "varied_break.jsonl"):
        shutil.copy2(ROOT / "search_teacher_gate_v1" / name, target / name)
    shutil.copy2(ROOT / "search_teacher_gate_v1" / "Dockerfile", root / "Dockerfile")
    shutil.copy2(ROOT / "search_teacher_gate_v1" / ".dockerignore", root / ".dockerignore")
    return root
