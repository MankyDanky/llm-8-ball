"""Stage a self-contained v12 runtime without submitting cloud resources."""

from __future__ import annotations

import shutil
from pathlib import Path

from decision_v11.packaging import stage_runtime as stage_v11_runtime


ROOT = Path(__file__).resolve().parents[1]


def stage_runtime(destination: str | Path) -> Path:
    root = stage_v11_runtime(destination)
    target = root / "decision_v12"
    target.mkdir()
    for name in ("__init__.py", "counterfactual_worker.py", "harness.py",
                 "probe.py", "probe_worker.py", "reward.py", "spec.py"):
        shutil.copy2(ROOT / "decision_v12" / name, target / name)
    # league_v9.transition_quality uses the v6 next-pot geometry proxy.
    # These modules are absent from the v11 staging context.
    for package, names in {
        "league_v9": ("__init__.py", "reward.py"),
        "physics_v6": ("__init__.py", "reward.py"),
        "physics_v3": ("reward.py",),
    }.items():
        location = root / package
        location.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / package / name, location / name)
    shutil.copy2(ROOT / "decision_v12" / "Dockerfile", root / "Dockerfile")
    return root
