"""Evaluation metrics for seabed-change predictions.

MAE  = mean |y_pred - y_true|                [m]
RMSE = sqrt(mean (y_pred - y_true)^2)        [m]
R^2  = 1 - SS_res / SS_tot                   [-]  (can be negative: worse than predicting the mean)
Bias = mean (y_pred - y_true)                [m]  (positive = over-predicts deposition)
Skill vs persistence = 1 - RMSE_model / RMSE_persistence   [-]
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R^2 and bias for 1-D arrays."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "bias": np.nan}
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"n": int(y_true.size), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan, "bias": float(np.mean(err))}


def timed_predict(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> tuple[np.ndarray, float]:
    """Run a prediction and return (predictions, runtime per 1000 samples [ms])."""
    t0 = time.perf_counter()
    y = predict(X)
    dt = time.perf_counter() - t0
    return y, 1000.0 * dt / max(len(X), 1) * 1000.0


def plausibility_flags(y_pred: np.ndarray, limit_m: float, depth: np.ndarray | None = None) -> dict[str, float]:
    """Count predictions outside physically plausible limits.

    Flags |dz| > limit_m, and deposition larger than the local water depth (bed would
    rise above the water surface) when ``depth`` is given.
    """
    y_pred = np.asarray(y_pred)
    too_big = np.abs(y_pred) > limit_m
    out = {"n_abs_exceeds_limit": int(too_big.sum())}
    if depth is not None:
        out["n_deposition_exceeds_depth"] = int((y_pred > np.asarray(depth)).sum())
    out["fraction_flagged"] = float((too_big | ((y_pred > depth) if depth is not None else False)).mean()) \
        if y_pred.size else 0.0
    return out


def interval_coverage(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, z: float = 1.96) -> float:
    """Fraction of observations inside mean +/- z*std. For a calibrated Gaussian, z = 1.96 -> 0.95."""
    y_true, mean, std = map(np.asarray, (y_true, mean, std))
    return float(np.mean(np.abs(y_true - mean) <= z * std)) if y_true.size else np.nan


def grouped_metrics(df: pd.DataFrame, pred_col: str, by: list[str]) -> pd.DataFrame:
    """Metrics per group (e.g. per horizon m or per navigation flag)."""
    rows = []
    for key, g in df.groupby(by):
        r = regression_metrics(g["dz_target"].to_numpy(), g[pred_col].to_numpy())
        r.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
        rows.append(r)
    return pd.DataFrame(rows)


def spatial_error_map(df: pd.DataFrame, pred_col: str, shape: tuple[int, int], statistic: str = "mae"
                      ) -> np.ndarray:
    """Per-cell error map (mean absolute error or bias) on the grid; NaN where no samples."""
    err = df[pred_col].to_numpy() - df["dz_target"].to_numpy()
    vals = np.abs(err) if statistic == "mae" else err
    out = np.full(shape, np.nan)
    tmp = pd.DataFrame({"j": df["j"].to_numpy(), "i": df["i"].to_numpy(), "e": vals}).groupby(["j", "i"])["e"].mean()
    jj = tmp.index.get_level_values(0).to_numpy()
    ii = tmp.index.get_level_values(1).to_numpy()
    out[jj, ii] = tmp.to_numpy()
    return out
