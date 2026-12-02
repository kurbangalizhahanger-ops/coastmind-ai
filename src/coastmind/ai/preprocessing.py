"""Feature engineering: turn one simulation snapshot into per-cell model inputs.

Every feature is computed ONLY from information available at the prediction time
t_k (and the previous snapshot t_{k-1}); the target uses the future snapshot
t_{k+m}. No future information leaks into the inputs.

Feature list (units):
    h [m], u [m/s], v [m/s], speed [m/s], eta [m], z_b [m], slope_x [-], slope_y [-],
    tau_max [Pa], theta_max [-], qx [m^2/s], qy [m^2/s], q_mag [m^2/s],
    div_q [m/s]  (discrete divergence of the transport incl. bed-slope term),
    dz_prev [m]  (bed change over the previous snapshot interval),
    hs_local [m], u_orbital [m/s], wind_speed [m/s], wind_dir_cos [-], wind_dir_sin [-],
    wave_height_offshore [m], wave_period [s], current_speed_bc [m/s], d50 [m],
    manning_n [s/m^(1/3)], dt_morph [s]  (morphological length of the prediction horizon)
Target:
    dz_target [m] = z_b(t_{k+m}) - z_b(t_k)
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from ..sediment.exner import flux_divergence, upwind_face_fluxes

FEATURES = [
    "h", "u", "v", "speed", "eta", "z_b", "slope_x", "slope_y", "tau_max", "theta_max",
    "qx", "qy", "q_mag", "div_q", "dz_prev", "hs_local", "u_orbital", "wind_speed",
    "wind_dir_cos", "wind_dir_sin", "wave_height_offshore", "wave_period", "current_speed_bc",
    "d50", "manning_n", "dt_morph",
]
TARGET = "dz_target"
MIN_DEPTH = 0.10          # cells shallower than this are not predicted [m]
OPEN_SIDES = {"west": True, "east": True, "south": True, "north": False}


def snapshot_feature_grids(ds: xr.Dataset, k: int, slope_coef: float = 1.6) -> dict[str, np.ndarray]:
    """All time-k features as (ny, nx) arrays, except ``dt_morph`` (horizon dependent)."""
    if not 0 <= k < ds.sizes["time"]:
        raise IndexError(f"snapshot index {k} out of range")
    solid = ds["mask_solid"].values.astype(bool)
    h = ds["h"].values[k].astype(float)
    u = ds["u"].values[k].astype(float)
    v = ds["v"].values[k].astype(float)
    z = ds["z_b"].values[k].astype(float)
    qx = ds["qx"].values[k].astype(float)
    qy = ds["qy"].values[k].astype(float)
    dx = float(ds.attrs["grid_dx_m"])
    dy = float(ds.attrs["grid_dy_m"])

    zs = np.where(solid, np.nan, z)
    gy, gx = np.gradient(zs, dy, dx)
    inactive = solid | (h < MIN_DEPTH)
    ff = upwind_face_fluxes(qx, qy, inactive, OPEN_SIDES, z_b=z, slope_coef=slope_coef, dx=dx, dy=dy)
    div_q = flux_divergence(ff, dx, dy)
    dz_prev = (z - ds["z_b"].values[k - 1].astype(float)) if k > 0 else np.zeros_like(z)
    wdir = np.deg2rad(float(ds.attrs.get("wind_direction_deg", 0.0)))
    shape = h.shape

    def full(val: float) -> np.ndarray:
        return np.full(shape, float(val))

    return {
        "h": h, "u": u, "v": v, "speed": np.hypot(u, v),
        "eta": np.nan_to_num(ds["eta"].values[k].astype(float)), "z_b": z,
        "slope_x": np.nan_to_num(gx), "slope_y": np.nan_to_num(gy),
        "tau_max": ds["tau_max"].values[k].astype(float), "theta_max": ds["theta_max"].values[k].astype(float),
        "qx": qx, "qy": qy, "q_mag": np.hypot(qx, qy), "div_q": div_q, "dz_prev": dz_prev,
        "hs_local": ds["hs_local"].values[k].astype(float), "u_orbital": ds["u_orbital"].values[k].astype(float),
        "wind_speed": full(ds["f_wind_speed"].values[k]), "wind_dir_cos": full(np.cos(wdir)),
        "wind_dir_sin": full(np.sin(wdir)), "wave_height_offshore": full(ds["f_wave_height"].values[k]),
        "wave_period": full(ds["f_wave_period"].values[k]), "current_speed_bc": full(ds["f_current_speed"].values[k]),
        "d50": full(ds.attrs["d50_m"]), "manning_n": full(ds.attrs["manning_n"]),
    }


def prediction_mask(ds: xr.Dataset, k: int) -> np.ndarray:
    """Cells for which a prediction is made: non-solid and h >= MIN_DEPTH at t_k."""
    solid = ds["mask_solid"].values.astype(bool)
    return (~solid) & (ds["h"].values[k] >= MIN_DEPTH)


def morph_dt(ds: xr.Dataset, k: int, m: int) -> float:
    """Morphological time between snapshots k and k+m [s]."""
    mt = ds["morph_time"].values
    return float(mt[k + m] - mt[k])


def feature_matrix(grids: dict[str, np.ndarray], cells: tuple[np.ndarray, np.ndarray], dt_morph: float
                   ) -> np.ndarray:
    """Stack the FEATURES for selected cells (j, i) into an (n, n_features) float32 array."""
    j, i = cells
    cols = []
    for name in FEATURES:
        if name == "dt_morph":
            cols.append(np.full(j.shape, dt_morph))
        else:
            cols.append(grids[name][j, i])
    return np.column_stack(cols).astype(np.float32)
