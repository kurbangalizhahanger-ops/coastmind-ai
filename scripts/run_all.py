"""Reproduce the complete project in order (approx. 20-30 min on an 8-core laptop).

    python scripts/run_all.py

Steps: tests -> verification -> dataset -> AI training -> experiments -> web export.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("pytest", [sys.executable, "-m", "pytest", "-q"]),
    ("verification", [sys.executable, "scripts/validate_model.py"]),
    ("dataset", [sys.executable, "scripts/generate_dataset.py"]),
    ("training", [sys.executable, "scripts/train_ai.py"]),
    ("experiments", [sys.executable, "scripts/run_experiments.py"]),
    ("web export", [sys.executable, "scripts/export_demo.py"]),
]


def main() -> None:
    for name, cmd in STEPS:
        t0 = time.perf_counter()
        print(f"\n=== {name}: {' '.join(cmd[1:])}", flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"=== {name} finished with code {r.returncode} in {time.perf_counter() - t0:.0f} s", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
