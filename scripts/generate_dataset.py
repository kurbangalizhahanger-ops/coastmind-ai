"""Generate the synthetic simulation dataset used for machine learning.

Runs every Latin-hypercube scenario from configs/scenarios.yaml (in parallel) and
stores one NetCDF file per scenario in data/synthetic/scenarios/, plus a metadata
JSON (data/metadata/dataset_metadata.json) and a CSV of scenario parameters.

Usage:
    python scripts/generate_dataset.py                 # all scenarios
    python scripts/generate_dataset.py --limit 4       # quick test
    python scripts/generate_dataset.py --jobs 4 --overwrite
"""

from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401
import pandas as pd
from joblib import Parallel, delayed

from coastmind import __version__
from coastmind.config import PROJECT_ROOT, load_all_configs
from coastmind.experiments.runner import run_scenario
from coastmind.experiments.scenarios import sample_dataset_scenarios

OUT_DIR = PROJECT_ROOT / "data" / "synthetic" / "scenarios"
META_DIR = PROJECT_ROOT / "data" / "metadata"


def _run_one(sc: dict, overwrite: bool) -> dict:
    path = OUT_DIR / f"{sc['scenario_id']}.nc"
    if path.exists() and not overwrite:
        return {"scenario_id": sc["scenario_id"], "status": "exists", "path": str(path)}
    t0 = time.perf_counter()
    try:
        ds = run_scenario(sc, path)
        return {"scenario_id": sc["scenario_id"], "status": "ok", "wall_s": time.perf_counter() - t0,
                "n_steps": ds.attrs["n_steps"], "sediment_mass_error_m3": float(ds.sediment_mass_error[-1]),
                "water_mass_error_m3": float(ds.water_mass_error[-1]), "path": str(path)}
    except Exception as exc:  # record and continue: one failed scenario must not stop the batch
        return {"scenario_id": sc["scenario_id"], "status": f"failed: {exc}", "path": ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="run only the first N scenarios")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all cores)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfgs = load_all_configs()
    scenarios = sample_dataset_scenarios(cfgs["scenarios"])
    if args.limit:
        scenarios = scenarios[: args.limit]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scenarios).to_csv(META_DIR / "dataset_scenarios.csv", index=False)

    t0 = time.perf_counter()
    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(_run_one)(sc, args.overwrite) for sc in scenarios)
    failed = [r for r in results if not (r["status"] in ("ok", "exists"))]
    meta = {
        "dataset": "CoastMind AI synthetic morphodynamic dataset",
        "nature": "SYNTHETIC numerical-model output for a HYPOTHETICAL port. Not observations.",
        "coastmind_version": __version__,
        "generator": "scripts/generate_dataset.py",
        "random_seed": cfgs["scenarios"]["dataset"]["seed"],
        "n_scenarios": len(scenarios), "n_failed": len(failed),
        "format": "NetCDF3 (xarray, scipy engine), one file per scenario",
        "schema_doc": "docs/dataset_schema.md",
        "simulation": cfgs["physics"]["simulation"],
        "morfac": cfgs["sediment"]["morphology"]["morfac"],
        "transport_formula": cfgs["sediment"]["transport"]["formula"],
        "runs": results,
        "total_wall_time_s": time.perf_counter() - t0,
    }
    (META_DIR / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done: {len(results) - len(failed)} ok, {len(failed)} failed, "
          f"{meta['total_wall_time_s']:.0f} s. Metadata -> {META_DIR / 'dataset_metadata.json'}")
    for r in failed:
        print("FAILED", r)


if __name__ == "__main__":
    main()
