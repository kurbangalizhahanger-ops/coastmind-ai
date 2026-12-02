"""Scenario-level physical diagnostics computed from a saved simulation dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from ..optimization.constraints import charted_depth, depth_deficit, dredge_volume
from ..sediment.deposition import deposited_volume, eroded_volume


def scenario_summary(ds: xr.Dataset, chart_datum_below_msl: float, required_depth: float,
                     change_threshold: float = 0.01) -> dict[str, Any]:
    """Key numbers for one scenario run (final snapshot vs initial bed)."""
    A = float(ds.attrs["grid_dx_m"]) * float(ds.attrs["grid_dy_m"])
    nav = ds["mask_navigation"].values.astype(bool)
    channel = ds["mask_channel"].values.astype(bool) | ds["mask_entrance"].values.astype(bool)
    solid = ds["mask_solid"].values.astype(bool)
    wet = ~solid & (ds["h"].values[-1] > 0.1)
    dz = ds["z_b"].values[-1] - ds["z_b_initial"].values
    speed = np.hypot(ds["u"].values, ds["v"].values)
    z_end = ds["z_b"].values[-1]
    z0 = ds["z_b_initial"].values
    q = np.hypot(ds["qx"].values[-1], ds["qy"].values[-1])
    return {
        "scenario_id": ds.attrs["scenario_id"],
        "morph_days": float(ds["morph_time"].values[-1] / 86400.0),
        "mean_speed_ms": float(speed[:, wet].mean()),
        "max_speed_ms": float(speed[:, ~solid].max()),
        "mean_speed_channel_ms": float(speed[:, channel].mean()),
        "max_tau_max_pa": float(ds["tau_max"].values[:, ~solid].max()),
        "mobile_fraction_final": float(ds["mobile"].values[-1][wet].mean()),
        "mean_q_m2s": float(q[wet].mean()),
        "deposition_volume_nav_m3": deposited_volume(dz, A, nav),
        "erosion_volume_nav_m3": eroded_volume(dz, A, nav),
        "net_bed_change_nav_m3": float(dz[nav].sum() * A),
        "deposition_volume_domain_m3": deposited_volume(dz, A, ~solid),
        "erosion_volume_domain_m3": eroded_volume(dz, A, ~solid),
        "max_deposition_m": float(dz[~solid].max()),
        "max_erosion_m": float(-dz[~solid].min()),
        "cells_changed_gt_threshold": int((np.abs(dz[~solid]) > change_threshold).sum()),
        "min_charted_depth_nav_initial_m": float(charted_depth(z0, chart_datum_below_msl)[nav].min()),
        "min_charted_depth_nav_final_m": float(charted_depth(z_end, chart_datum_below_msl)[nav].min()),
        "deficit_volume_initial_m3": dredge_volume(depth_deficit(z0, required_depth, chart_datum_below_msl, nav), A),
        "deficit_volume_final_m3": dredge_volume(depth_deficit(z_end, required_depth, chart_datum_below_msl, nav), A),
        "water_mass_error_m3": float(ds["water_mass_error"].values[-1]),
        "water_volume_m3": float(ds["water_volume"].values[-1]),
        "sediment_mass_error_m3": float(ds["sediment_mass_error"].values[-1]),
        "max_dz_per_step_m": float(ds.attrs.get("max_dz_step_m", np.nan)),
        "n_steps": int(ds.attrs.get("n_steps", 0)),
        "dt_min_s": float(ds.attrs.get("dt_min_s", np.nan)),
        "dt_max_s": float(ds.attrs.get("dt_max_s", np.nan)),
        "wall_time_s": float(ds.attrs.get("wall_time_s", np.nan)),
    }
