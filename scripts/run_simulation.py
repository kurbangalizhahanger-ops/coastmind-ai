"""Run one named scenario (S1-S6) and save NetCDF + a CSV snapshot + summary.

Usage:
    python scripts/run_simulation.py --scenario S3
    python scripts/run_simulation.py --scenario S4 --nx 30 --duration 10800   # quick coarse run
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from coastmind.config import PROJECT_ROOT, load_all_configs
from coastmind.experiments.evaluation import scenario_summary
from coastmind.experiments.runner import run_scenario
from coastmind.experiments.scenarios import named_scenarios
from coastmind.export.csv_export import snapshot_to_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="S3")
    ap.add_argument("--nx", type=int, default=None, help="override grid size (same physical extent)")
    ap.add_argument("--duration", type=float, default=None, help="total hydrodynamic time [s]")
    ap.add_argument("--formula", choices=["soulsby_van_rijn", "mpm_wong_parker"], default=None)
    ap.add_argument("--suspended", action="store_true", help="enable the suspended-load extension")
    ap.add_argument("--out", default=None, help="output NetCDF path")
    args = ap.parse_args()

    cfgs = load_all_configs()
    scen = named_scenarios(cfgs["scenarios"])
    if args.scenario not in scen:
        raise SystemExit(f"Unknown scenario {args.scenario}; choose from {list(scen)}")
    overrides = {}
    if args.duration:
        overrides["duration_s"] = args.duration
    if args.formula:
        overrides["formula"] = args.formula
    if args.suspended:
        overrides["suspended"] = True
    out = args.out or PROJECT_ROOT / "results" / "scenarios" / f"{args.scenario}_single.nc"
    ds = run_scenario(scen[args.scenario], out, cfgs, nx=args.nx, verbose=True, **overrides)
    csv = snapshot_to_csv(ds, ds.sizes["time"] - 1, PROJECT_ROOT / "results" / "tables" /
                          f"{args.scenario}_final_snapshot.csv")
    s = scenario_summary(ds, float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"]),
                         float(cfgs["experiments"]["dredging"]["required_charted_depth_m"]))
    print(json.dumps(s, indent=2))
    print(f"NetCDF: {out}\nCSV:    {csv}")


if __name__ == "__main__":
    main()
