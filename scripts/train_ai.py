"""Train and evaluate all seabed-change predictors on held-out scenarios.

Requires the dataset from scripts/generate_dataset.py.

Usage:
    python scripts/train_ai.py                   # full pipeline (tables cached in data/processed)
    python scripts/train_ai.py --rebuild         # rebuild sample tables
    python scripts/train_ai.py --no-lstm --no-sensitivity
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from coastmind.ai.training import run_training_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="rebuild sample tables from NetCDF")
    ap.add_argument("--no-lstm", action="store_true")
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args()
    out = run_training_pipeline(rebuild_tables=args.rebuild, run_sensitivity=not args.no_sensitivity,
                                run_lstm=not args.no_lstm)
    pd.set_option("display.width", 160)
    m = out["metrics"]
    cols = ["split", "region", "model", "n", "mae", "rmse", "r2", "bias", "skill_vs_persistence",
            "runtime_ms_per_1000"]
    print(m[cols].round(5).to_string(index=False))
    s = out["summary"]
    print("\nRows:", s["n_rows"])
    print("Uncertainty (RF ensemble-spread interval coverage):", s["uncertainty"])
    print("LSTM:", s["lstm"])
    print(f"Total time {s['total_time_s']:.0f} s")


if __name__ == "__main__":
    main()
