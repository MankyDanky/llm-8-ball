"""Stage the decision pilot on the previously verified v8 physics guard."""

from __future__ import annotations

import shutil
from pathlib import Path

from league_v8.packaging import stage_runtime as stage_guarded_runtime

from decision_v10.dataset import verify_pilot_source


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    """Create a self-contained build context without uploading anything."""
    verify_pilot_source()
    root = stage_guarded_runtime(destination)
    target = root / "decision_v10"
    target.mkdir()
    for name in ("__init__.py", "dataset.py", "harness.py", "opponent.py",
                 "reward.py", "spec.py", "pilot_selection.json"):
        shutil.copy2(ROOT / "decision_v10" / name, target / name)
    source_data = root / "physics_v6"
    source_data.mkdir(exist_ok=True)
    for name in ("tasks.jsonl", "tasks.index.json"):
        shutil.copy2(ROOT / "physics_v6" / name, source_data / name)
    shutil.copy2(ROOT / "play" / "rack.py", root / "play" / "rack.py")
    shutil.copy2(ROOT / "decision_v10" / "Dockerfile", root / "Dockerfile")
    return root
