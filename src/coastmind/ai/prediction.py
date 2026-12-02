"""Prediction interface: environmental state in -> future seabed and navigation depth out."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from ..config import PROJECT_ROOT
from .baselines import BaseModel
from .preprocessing import feature_matrix, morph_dt, prediction_mask, snapshot_feature_grids

MODEL_DIR = PROJECT_ROOT / "results" / "models"


@dataclass
class SeabedPrediction:
    """Gridded prediction result. Arrays (ny, nx); NaN where no prediction is made."""

    model: str
    dz: np.ndarray                    # predicted bed change [m]
    z_future: np.ndarray              # predicted future bed elevation [m, MODEL_MSL]
    charted_depth: np.ndarray         # predicted depth below chart datum [m]
    uncertainty_std: np.ndarray | None  # ensemble spread [m] (NOT a calibrated probability)
    horizon_morph_s: float            # morphological prediction horizon [s]
    flagged_implausible: int          # number of cells with |dz| above the plausibility limit

    def summary(self, nav_mask: np.ndarray) -> dict[str, Any]:
        cd = self.charted_depth[nav_mask]
        return {"model": self.model, "horizon_days": self.horizon_morph_s / 86400.0,
                "mean_dz_nav_m": float(np.nanmean(self.dz[nav_mask])),
                "min_charted_depth_nav_m": float(np.nanmin(cd)) if cd.size else np.nan,
                "flagged_implausible": self.flagged_implausible}


def load_model(name: str, model_dir: str | Path = MODEL_DIR) -> BaseModel:
    path = Path(model_dir) / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model file {path} not found - run scripts/train_ai.py first")
    return BaseModel.load(path)


def predict_seabed(model: BaseModel, ds: xr.Dataset, k: int, m: int, chart_datum_below_msl: float,
                   plausibility_limit: float = 2.0, slope_coef: float = 1.6) -> SeabedPrediction:
    """Predict z_b(t_{k+m}) from the state at snapshot k of scenario dataset ``ds``.

    The state must contain the hydrodynamic and sediment fields at t_k (and t_{k-1} for
    the dz_prev feature). Only snapshot times are supported because the horizon is
    expressed in snapshot intervals (the model was trained that way).
    """
    if k + m >= ds.sizes["time"]:
        raise ValueError("Horizon extends beyond the available morphological time axis")
    grids = snapshot_feature_grids(ds, k, slope_coef)
    mask = prediction_mask(ds, k)
    cells = np.nonzero(mask)
    X = feature_matrix(grids, cells, morph_dt(ds, k, m))
    shape = mask.shape
    dz = np.full(shape, np.nan)
    std = None
    if getattr(model, "supports_uncertainty", False):
        mean, s = model.predict_with_uncertainty(X)
        dz[cells] = mean
        std = np.full(shape, np.nan)
        std[cells] = s
    else:
        dz[cells] = model.predict(X)
    z_now = ds["z_b"].values[k].astype(float)
    z_future = np.where(mask, z_now + np.nan_to_num(dz), np.nan)
    charted = -chart_datum_below_msl - z_future   # depth below chart datum (positive down)
    flagged = int(np.nansum(np.abs(dz) > plausibility_limit))
    return SeabedPrediction(model=getattr(model, "name", "model"), dz=dz, z_future=z_future,
                            charted_depth=charted, uncertainty_std=std, horizon_morph_s=morph_dt(ds, k, m),
                            flagged_implausible=flagged)
