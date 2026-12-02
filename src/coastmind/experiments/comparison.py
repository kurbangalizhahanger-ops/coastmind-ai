"""Model and strategy comparisons on experiment scenarios, and sensitivity studies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ..ai.evaluation import regression_metrics
from ..ai.prediction import predict_seabed
from ..optimization.constraints import DredgingConstraints
from ..optimization.cost_model import CostModel
from ..optimization.dredging import evaluate_plan, lp_plan, priority_map, threshold_plan
from .evaluation import scenario_summary


def constraints_from_config(cfgs: dict, ds: xr.Dataset) -> DredgingConstraints:
    d = cfgs["experiments"]["dredging"]
    return DredgingConstraints(
        required_depth=float(d["required_charted_depth_m"]),
        chart_datum_below_msl=float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"]),
        max_excavation=float(d["max_excavation_m"]), capacity_m3=float(d["capacity_m3"]),
        budget=float(d["budget_hcu"]), advance_maintenance=float(d["advance_maintenance_m"]),
        exclusion_mask=ds["mask_exclusion"].values.astype(bool))


def _masks(ds: xr.Dataset) -> dict[str, np.ndarray]:
    return {k[5:]: ds[k].values.astype(bool) for k in ds.data_vars if k.startswith("mask_")}


def ai_prediction_metrics(ds: xr.Dataset, models: dict[str, Any], k0: int, m: int, cd_below: float,
                          slope_coef: float = 1.6) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Grid-wide prediction error of each model for one scenario (t_k0 -> t_k0+m)."""
    nav = ds["mask_navigation"].values.astype(bool)
    truth = ds["z_b"].values[k0 + m] - ds["z_b"].values[k0]
    rows, preds = [], {}
    for name, model in models.items():
        p = predict_seabed(model, ds, k0, m, cd_below, slope_coef=slope_coef)
        preds[name] = p
        ok = np.isfinite(p.dz)
        for region, sel in (("all", ok), ("navigation", ok & nav)):
            r = regression_metrics(truth[sel], p.dz[sel])
            r.update({"scenario_id": ds.attrs["scenario_id"], "model": name, "region": region,
                      "flagged_implausible": p.flagged_implausible})
            rows.append(r)
    return pd.DataFrame(rows), preds


def dredging_comparison(ds: xr.Dataset, cfgs: dict, predicted_z: dict[str, np.ndarray], k0: int, m: int,
                        safety_margin: dict[str, float]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compare reactive, threshold, AI-LP (per model) and oracle strategies on one scenario."""
    cons = constraints_from_config(cfgs, ds)
    cost = CostModel.from_config(cfgs["experiments"]["dredging"])
    A = float(ds.attrs["grid_dx_m"]) * float(ds.attrs["grid_dy_m"])
    masks = _masks(ds)
    nav = masks["navigation"]
    env = ds["environmental_weight"].values.astype(float)
    pr = priority_map(masks)
    z_now = ds["z_b"].values[k0].astype(float)
    z_true = ds["z_b"].values[k0 + m].astype(float)
    trig = float(cfgs["experiments"]["dredging"]["trigger_margin_m"])
    plans = {"no_predictive_maintenance": np.zeros_like(z_now),
             "threshold": threshold_plan(z_now, cons, nav, trig, A, cost)}
    for name, zp in predicted_z.items():
        zp = np.where(np.isfinite(zp), zp, z_now)
        plans[f"ai_lp_{name}"] = lp_plan(zp, cons, nav, env, pr, A, cost, safety_margin.get(name, 0.0)).cut
    plans["oracle_lp"] = lp_plan(z_true, cons, nav, env, pr, A, cost, 0.0).cut
    rows = []
    for name, cut in plans.items():
        ev = evaluate_plan(cut, z_true, cons, nav, env, A, cost)
        ev.pop("post_dredge_charted_depth")
        ev.update({"scenario_id": ds.attrs["scenario_id"], "strategy": name,
                   "constraints_ok": all(cons.check_plan(cut, nav, A, cost.unit_cost, cost.mobilisation).values())})
        rows.append(ev)
    return pd.DataFrame(rows), plans


def sensitivity_row(ds: xr.Dataset, cfgs: dict, study: str, value: Any) -> dict[str, Any]:
    """Diagnostics used to compare sensitivity runs."""
    d = cfgs["experiments"]["dredging"]
    s = scenario_summary(ds, float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"]),
                         float(d["required_charted_depth_m"]))
    keep = ["mean_speed_ms", "mean_speed_channel_ms", "max_speed_ms", "mean_q_m2s", "deposition_volume_nav_m3",
            "erosion_volume_nav_m3", "net_bed_change_nav_m3", "max_deposition_m", "max_erosion_m",
            "water_mass_error_m3", "sediment_mass_error_m3", "n_steps", "dt_min_s", "wall_time_s"]
    row = {"study": study, "value": value, "grid_nx": int(ds.attrs["grid_nx"])}
    row.update({k: s[k] for k in keep})
    return row
