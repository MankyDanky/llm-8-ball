"""Stage one guarded runtime for both arms of the same-checkpoint prompt gate."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime
from prompt_gate_v12.openings import audit_prior_openings


ROOT = Path(__file__).resolve().parents[1]
PINNED_SOURCE_SHA256 = {
    "play/server.py": "27995131f8ffdfc54e302a0056107144a544e731bc335c08023c0d8ad91d19e3",
    "play/rack.py": "447e8288bd1e0fa2d00b43c170c5fa5d3d4662aae1924211a14dc0120e44780a",
    "physics_v3/prompt.py": "bd9938133f982eae2bb2c2b14696e0510a5302aa898357932482b6549e6fa277",
    "physics_v3/schema.py": "fd6736ab4e94df9ee9b314f5adfaf1977ac5a1a8cd42dd477fb2b41ab6244216",
    "league_v4/harness.py": "67cb63b54f2a17ffa3479658bfcbc84a9183876cb09005a3f67edc305060a9d9",
    "physics_v8/guard.py": "847cfe79a357e5c76bb0807faa4ebde8a31842ad337ebfce05fa2347bb7b55be",
    "prompt_v12/coverage.py": "c8f5b149cab006a0194d364a23db4bcce1bee227e4b4532cf141c6f495d14be9",
    "prompt_gate_v12/openings.jsonl": "3eb2842ec9e61bf72baf7ec3519e852df139498bb1d0b2e546a55038edc0d32e",
}


def stage_runtime(destination: str | Path) -> Path:
    audit_prior_openings()
    root = stage_guarded_runtime(destination)
    for name, expected in PINNED_SOURCE_SHA256.items():
        # The prompt A/B is already running on this immutable source. Keep its
        # original playable server bytes for reproducible native replay while
        # the local server gains later opt-in prompt modes.
        source = (ROOT / "prompt_gate_v12/frozen_play_server.py"
                  if name == "play/server.py" else ROOT / name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Prompt gate source changed: {name}")
    shutil.copy2(ROOT / "prompt_gate_v12/frozen_play_server.py", root / "play/server.py")
    shutil.copy2(ROOT / "play/rack.py", root / "play/rack.py")
    target = root / "prompt_v12"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "coverage.py"):
        shutil.copy2(ROOT / "prompt_v12" / name, target / name)
    target = root / "prompt_gate_v12"
    target.mkdir(exist_ok=True)
    for name in ("__init__.py", "harness.py", "openings.py", "openings.jsonl",
                 "spec.py"):
        shutil.copy2(ROOT / "prompt_gate_v12" / name, target / name)
    shutil.copy2(ROOT / "prompt_gate_v12/Dockerfile", root / "Dockerfile")
    shutil.copy2(ROOT / "prompt_gate_v12/.dockerignore", root / ".dockerignore")
    return root


def runtime_digest(root: str | Path) -> str:
    root = Path(root)
    hashes = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in root.rglob("*") if path.is_file() and path.suffix != ".pyc"}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()
