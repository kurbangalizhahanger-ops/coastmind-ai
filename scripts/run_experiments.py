"""Run the named experiments S1-S6, AI predictions, dredging comparison, sensitivity and figures.

Requires trained models (scripts/train_ai.py).

Usage:
    python scripts/run_experiments.py                    # everything
    python scripts/run_experiments.py --skip-sensitivity # faster
    python scripts/run_experiments.py --overwrite        # re-run simulations
"""

from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from coastmind.ai.prediction import load_model
from coastmind.config import PROJECT_ROOT, load_all_configs
from coastmind.experiments.comparison import (ai_prediction_metrics, constraints_from_config, dredging_comparison,
                                              sensitivity_row)
from coastmind.experiments.evaluation import scenario_summary
from coastmind.experiments.runner import load_dataset, run_scenario
from coastmind.experiments.scenarios import named_scenarios
from coastmind.optimization.cost_model import CostModel
from coastmind.optimization.dredging import evaluate_plan, priority_map
from coastmind.optimization.scheduler import build_schedule
from coastmind.visualization import figures as F

SCN_DIR = PROJECT_ROOT / "results" / "scenarios"
TAB = PROJECT_ROOT / "results" / "tables"
FIG = PROJECT_ROOT / "results" / "figures"
PRED = PROJECT_ROOT / "results" / "predictions"
META = PROJECT_ROOT / "results" / "metadata"
MODELS = ["persistence", "exner_extrapolation", "random_forest", "xgboost", "hybrid_random_forest", "hybrid_xgboost"]
PLAN_MODELS = ["hybrid_random_forest", "random_forest", "xgboost"]


def _run_named(sc, overwrite):
    path = SCN_DIR / f"{sc['scenario_id']}.nc"
    if path.exists() and not overwrite:
        return str(path)
    run_scenario(sc, path)
    return str(path)


def _run_sensitivity(sc, study, value, nx, overrides, duration):
    ds = run_scenario(sc, None, None, nx=nx, duration_s=duration, **overrides)
    return sensitivity_row(ds, load_all_configs(), study, value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-sensitivity", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    t0 = time.perf_counter()
    for d in (SCN_DIR, TAB, FIG, PRED, META):
        d.mkdir(parents=True, exist_ok=True)
    cfgs = load_all_configs()
    scen = named_scenarios(cfgs["scenarios"])
    dcfg = cfgs["experiments"]["dredging"]
    cd_below = float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"])
    req = float(dcfg["required_charted_depth_m"])
    k0, m = int(dcfg["plan_start_snapshot"]), int(dcfg["plan_horizon_snapshots"])
    slope = float(cfgs["sediment"]["transport"]["bed_slope_coefficient"])

    # 1. physical simulations ---------------------------------------------------------
    print("[1/6] Running named scenarios S1-S6 ...")
    Parallel(n_jobs=args.jobs)(delayed(_run_named)(sc, args.overwrite) for sc in scen.values())
    dss = {sid: load_dataset(SCN_DIR / f"{sid}.nc") for sid in scen}
    summ = pd.DataFrame([dict(scenario_summary(ds, cd_below, req), description=scen[s]["description"])
                         for s, ds in dss.items()])
    summ.to_csv(TAB / "scenario_summary.csv", index=False)

    # 2. AI predictions on the experiment scenarios ------------------------------------
    print("[2/6] AI predictions ...")
    models = {name: load_model(name) for name in MODELS}
    train_summary = json.loads((META / "training_summary.json").read_text())
    k_safety = float(dcfg["ai_safety_factor_rmse"])
    margins = {n: k_safety * float(train_summary["validation_rmse_navigation_m"].get(n, 0.0)) for n in PLAN_MODELS}
    ai_rows, dredge_rows, all_preds, all_plans = [], [], {}, {}
    for sid, ds in dss.items():
        mdf, preds = ai_prediction_metrics(ds, models, k0, m, cd_below, slope)
        ai_rows.append(mdf)
        all_preds[sid] = preds
        np.savez_compressed(PRED / f"{sid}_predictions.npz", k0=k0, m=m,
                            truth=ds["z_b"].values[k0 + m] - ds["z_b"].values[k0],
                            **{f"dz_{n}": p.dz for n, p in preds.items()},
                            **{f"std_{n}": p.uncertainty_std for n, p in preds.items()
                               if p.uncertainty_std is not None})
        # 3. dredging comparison ------------------------------------------------------
        zpred = {n: preds[n].z_future for n in PLAN_MODELS}
        ddf, plans = dredging_comparison(ds, cfgs, zpred, k0, m, margins)
        dredge_rows.append(ddf)
        all_plans[sid] = plans
        np.savez_compressed(PRED / f"{sid}_dredge_plans.npz", **plans)
    ai_df = pd.concat(ai_rows, ignore_index=True)
    ai_df.to_csv(TAB / "experiment_ai_metrics.csv", index=False)
    dr_df = pd.concat(dredge_rows, ignore_index=True)
    dr_df.to_csv(TAB / "dredging_comparison.csv", index=False)
    print("[3/6] Dredging comparison written")

    # schedule for the representative scenario
    ds3 = dss["S3"]
    masks = {k[5:]: ds3[k].values.astype(bool) for k in ds3.data_vars if k.startswith("mask_")}
    A = float(ds3.attrs["grid_dx_m"]) * float(ds3.attrs["grid_dy_m"])
    sched = build_schedule(all_plans["S3"]["ai_lp_hybrid_random_forest"], priority_map(masks), ds3["x"].values,
                           ds3["y"].values, A)
    sched.to_csv(TAB / "dredging_schedule_S3.csv", index=False)

    # 4. sensitivity --------------------------------------------------------------------
    sens = None
    if args.skip_sensitivity and (TAB / "sensitivity.csv").exists():
        sens = pd.read_csv(TAB / "sensitivity.csv")   # reuse earlier results for the figure
    if not args.skip_sensitivity:
        print("[4/6] Sensitivity runs ...")
        sc = cfgs["experiments"]["sensitivity"]
        base = scen[sc["base_scenario"]]
        dur = float(sc["duration_s"])
        jobs = [(base, "grid nx", n, n, {}) for n in sc["grid_sizes"]]
        jobs += [(base, "CFL number", c, None, {"cfl": c}) for c in sc["cfl_values"]]
        jobs += [(base, "Manning n", n, None, {"manning_n": n}) for n in sc["manning_n"]]
        jobs += [(base, "d50 [m]", d, None, {"d50": d}) for d in sc["d50_m"]]
        jobs += [(base, "theta_cr factor", f, None, {"theta_cr_factor": f}) for f in sc["theta_cr_factor"]]
        jobs += [(dict(base, current_speed_ms=v), "current speed [m/s]", v, None, {}) for v in sc["current_speed_ms"]]
        rows = Parallel(n_jobs=args.jobs, verbose=2)(delayed(_run_sensitivity)(s, st, v, nx, ov, dur)
                                                     for s, st, v, nx, ov in jobs)
        sens = pd.DataFrame(rows)
        sens.to_csv(TAB / "sensitivity.csv", index=False)

    # 5. figures ------------------------------------------------------------------------
    print("[5/6] Figures ...")
    caps = {}
    kf = ds3.sizes["time"] - 1
    caps["fig01_initial_bathymetry.png"] = F.fig_bathymetry(ds3, FIG / "fig01_initial_bathymetry.png", "initial")[1]
    caps["fig02_final_bathymetry.png"] = F.fig_bathymetry(ds3, FIG / "fig02_final_bathymetry.png", "final")[1]
    caps["fig03_water_depth.png"] = F.fig_scalar_field(
        ds3, FIG / "fig03_water_depth.png", "h", kf, "viridis", "water depth h [m]", "Water depth",
        "Water depth h = eta - z_b in metres.", 0, 16)[1]
    sp = np.hypot(ds3["u"].values[kf], ds3["v"].values[kf])
    caps["fig04_current_speed.png"] = F.fig_velocity(ds3, FIG / "fig04_current_speed.png", kf, vectors=False)[1]
    caps["fig05_current_vectors.png"] = F.fig_velocity(ds3, FIG / "fig05_current_vectors.png", kf, vectors=True)[1]
    eta = ds3["eta"].values[kf]
    caps["fig06_water_level.png"] = F.fig_scalar_field(
        ds3, FIG / "fig06_water_level.png", "eta", kf, "coolwarm", "eta [m, MODEL_MSL]", "Water surface elevation",
        "Free-surface elevation eta in metres relative to the model mean sea level.",
        float(np.nanmin(eta)), float(np.nanmax(eta)))[1]
    caps["fig07_bed_shear_stress.png"] = F.fig_scalar_field(
        ds3, FIG / "fig07_bed_shear_stress.png", "tau_max", kf, "plasma", "tau_max [Pa]", "Bed shear stress",
        "Maximum combined wave-current skin-friction bed shear stress tau_max (Pa, Soulsby 1997).")[1]
    caps["fig08_sediment_transport.png"] = F.fig_transport(ds3, FIG / "fig08_sediment_transport.png", kf)[1]
    caps["fig09_erosion.png"] = F.fig_bed_change(ds3, FIG / "fig09_erosion.png", "erosion")[1]
    caps["fig10_deposition.png"] = F.fig_bed_change(ds3, FIG / "fig10_deposition.png", "deposition")[1]
    caps["fig11_bed_change.png"] = F.fig_bed_change(ds3, FIG / "fig11_bed_change.png", "difference")[1]
    p3 = all_preds["S3"]
    truth = ds3["z_b"].values[k0 + m] - ds3["z_b"].values[k0]
    days = p3["hybrid_random_forest"].horizon_morph_s / 86400
    caps["fig12_ai_prediction_hybrid_rf.png"] = F.fig_prediction_maps(
        ds3, FIG / "fig12_ai_prediction_hybrid_rf.png", truth, p3["hybrid_random_forest"].dz,
        "hybrid Random Forest", days)[1]
    caps["fig13_ai_prediction_rf.png"] = F.fig_prediction_maps(
        ds3, FIG / "fig13_ai_prediction_rf.png", truth, p3["random_forest"].dz, "Random Forest", days)[1]
    caps["fig14_model_comparison.png"] = F.fig_model_comparison(
        pd.read_csv(TAB / "model_metrics.csv"), FIG / "fig14_model_comparison.png")[1]
    cons = constraints_from_config(cfgs, ds3)
    cost = CostModel.from_config(dcfg)
    plan = all_plans["S3"]["ai_lp_hybrid_random_forest"]
    ev = evaluate_plan(plan, ds3["z_b"].values[k0 + m], cons, masks["navigation"],
                       ds3["environmental_weight"].values, A, cost)
    caps["fig15_dredging_plan_compliance.png"] = F.fig_dredging(
        ds3, FIG / "fig15_dredging_plan_compliance.png", plan, ev["post_dredge_charted_depth"], req,
        "AI-assisted LP (hybrid RF)")[1]
    ev0 = evaluate_plan(np.zeros_like(plan), ds3["z_b"].values[k0 + m], cons, masks["navigation"],
                        ds3["environmental_weight"].values, A, cost)
    caps["fig16_compliance_no_dredging.png"] = F.fig_dredging(
        ds3, FIG / "fig16_compliance_no_dredging.png", np.zeros_like(plan), ev0["post_dredge_charted_depth"], req,
        "no predictive maintenance")[1]
    caps["fig17_strategy_comparison.png"] = F.fig_strategy_comparison(dr_df, FIG / "fig17_strategy_comparison.png")[1]
    caps["fig18_feature_importance.png"] = F.fig_feature_importance(
        pd.read_csv(TAB / "feature_importance.csv"), FIG / "fig18_feature_importance.png")[1]
    caps["fig19_timeseries_S6.png"] = F.fig_timeseries(dss["S6"], FIG / "fig19_timeseries_S6.png")[1]
    if sens is not None:
        caps["fig20_sensitivity.png"] = F.fig_sensitivity(sens, FIG / "fig20_sensitivity.png")[1]
    F.write_captions(caps, FIG / "captions.md")

    # 6. metadata ------------------------------------------------------------------------
    meta = {"generated_by": "scripts/run_experiments.py", "plan_start_snapshot": k0, "plan_horizon_snapshots": m,
            "safety_margins_m": margins, "scenarios": list(scen), "wall_time_s": time.perf_counter() - t0,
            "max_speed_S3_ms": float(sp.max())}
    (META / "experiments_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[6/6] Done in", round(time.perf_counter() - t0), "s")
    print(summ[["scenario_id", "mean_speed_ms", "deposition_volume_nav_m3", "max_deposition_m", "max_erosion_m",
                "sediment_mass_error_m3"]].round(4).to_string(index=False))
    g = dr_df.groupby("strategy")[["planned_volume_m3", "remaining_shortfall_volume_m3", "compliance_fraction",
                                   "total_cost_hcu"]].mean()
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
