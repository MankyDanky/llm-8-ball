"""Stage only the pinned guarded playable runtime and gate code."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime
from search_guided_promotion_v1.openings import audit_prior_openings


ROOT = Path(__file__).resolve().parents[1]
PINNED_SHA256 = {
    "physics_v3/prompt.py": "bd9938133f982eae2bb2c2b14696e0510a5302aa898357932482b6549e6fa277",
    "physics_v3/schema.py": "fd6736ab4e94df9ee9b314f5adfaf1977ac5a1a8cd42dd477fb2b41ab6244216",
    "league_v4/harness.py": "67cb63b54f2a17ffa3479658bfcbc84a9183876cb09005a3f67edc305060a9d9",
    "league_v4/opponents.py": "0653e7b2699b343f1b09ff58b8c3dd8a2aff1fb3ae5d48ece576b2eb731d0966",
    "physics_v8/guard.py": "847cfe79a357e5c76bb0807faa4ebde8a31842ad337ebfce05fa2347bb7b55be",
}


def stage_runtime(destination: str | Path) -> Path:
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    for relative, expected in PINNED_SHA256.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Playable full-control source changed: {relative}")
    for package, names in (
        ("decision_v10", ("__init__.py", "opponent.py")),
        ("decision_v11", ("__init__.py", "constants.py", "opponent.py")),
        ("search_guided_promotion_v1",
         ("__init__.py", "harness.py", "openings.py", "spec.py",
          "dev_post.jsonl", "dev_break.jsonl", "confirm_post.jsonl",
          "confirm_break.jsonl")),
    ):
        target = root / package
        target.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, target / name)
    shutil.copy2(ROOT / "search_guided_promotion_v1" / "Dockerfile",
                 root / "Dockerfile")
    shutil.copy2(ROOT / "search_guided_promotion_v1" / ".dockerignore",
                 root / ".dockerignore")
    return root
