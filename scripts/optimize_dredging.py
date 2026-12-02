"""Dredging decision support for one experiment scenario.

Predicts the future seabed with a trained model, solves the dredging LP, compares it with
the threshold and reactive strategies and writes the plan, schedule and comparison.
Costs are in HYPOTHETICAL cost units (HCU).

Usage:
    python scripts/optimize_dredging.py --scenario S3 --model hybrid_random_forest
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from coastmind.ai.prediction import load_model, predict_seabed
from coastmind.config import PROJECT_ROOT, load_all_configs
from coastmind.experiments.comparison import dredging_comparison
from coastmind.experiments.runner import load_dataset
from coastmind.optimization.dredging import priority_map
from coastmind.optimization.scheduler import build_schedule


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="S3")
    ap.add_argument("--model", default="hybrid_random_forest")
    args = ap.parse_args()
    cfgs = load_all_configs()
    d = cfgs["experiments"]["dredging"]
    path = PROJECT_ROOT / "results" / "scenarios" / f"{args.scenario}.nc"
    if not path.exists():
        raise SystemExit(f"{path} missing - run scripts/run_experiments.py first")
    ds = load_dataset(path)
    k0, m = int(d["plan_start_snapshot"]), int(d["plan_horizon_snapshots"])
    cd = float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"])
    model = load_model(args.model)
    pred = predict_seabed(model, ds, k0, m, cd, slope_coef=float(cfgs["sediment"]["transport"]["bed_slope_coefficient"]))
    summary = json.loads((PROJECT_ROOT / "results" / "metadata" / "training_summary.json").read_text())
    margin = float(d["ai_safety_factor_rmse"]) * float(summary["validation_rmse_navigation_m"][args.model])
    df, plans = dredging_comparison(ds, cfgs, {args.model: pred.z_future}, k0, m, {args.model: margin})
    out_dir = PROJECT_ROOT / "results" / "tables"
    df.to_csv(out_dir / f"dredging_{args.scenario}_{args.model}.csv", index=False)
    masks = {k[5:]: ds[k].values.astype(bool) for k in ds.data_vars if k.startswith("mask_")}
    A = float(ds.attrs["grid_dx_m"]) * float(ds.attrs["grid_dy_m"])
    sched = build_schedule(plans[f"ai_lp_{args.model}"], priority_map(masks), ds["x"].values, ds["y"].values, A)
    sched.to_csv(out_dir / f"dredging_schedule_{args.scenario}_{args.model}.csv", index=False)
    cols = ["strategy", "planned_volume_m3", "remaining_shortfall_volume_m3", "compliance_fraction",
            "min_charted_depth_m", "total_cost_hcu", "constraints_ok"]
    print(f"Prediction horizon: {pred.horizon_morph_s / 86400:.1f} morphological days; safety margin {margin:.3f} m")
    print(df[cols].round(3).to_string(index=False))
    print(f"Schedule: {len(sched)} cells, {sched['day'].max() if len(sched) else 0} working days "
          f"(assumed production rate). Costs are hypothetical (HCU).")
    print(f"Plan max cut {np.max(plans[f'ai_lp_{args.model}']):.2f} m")


if __name__ == "__main__":
    main()
