"""Bathymetry preprocessing: missing data, interpolation to the model grid, smoothing."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter


def fill_missing_nearest(arr: np.ndarray) -> np.ndarray:
    """Fill NaN cells with the value of the nearest valid cell (no extrapolated trends)."""
    arr = np.asarray(arr, dtype=float)
    bad = ~np.isfinite(arr)
    if not bad.any():
        return arr.copy()
    if bad.all():
        raise ValueError("Array contains no valid values")
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def interpolate_points_to_grid(xp: np.ndarray, yp: np.ndarray, zp: np.ndarray, xg: np.ndarray, yg: np.ndarray,
                               method: str = "linear") -> tuple[np.ndarray, np.ndarray]:
    """Interpolate scattered soundings (x, y, z) to grid centres.

    Returns (z_grid, filled_mask). Cells outside the convex hull of the data are filled
    with nearest-neighbour values and flagged in ``filled_mask`` so users can see where
    the bathymetry is extrapolated.
    """
    if method not in ("linear", "nearest", "cubic"):
        raise ValueError("method must be linear, nearest or cubic")
    xp, yp, zp = (np.asarray(a, dtype=float).ravel() for a in (xp, yp, zp))
    ok = np.isfinite(xp) & np.isfinite(yp) & np.isfinite(zp)
    if ok.sum() < 3:
        raise ValueError("Need at least 3 valid soundings")
    X, Y = np.meshgrid(xg, yg)
    z = griddata((xp[ok], yp[ok]), zp[ok], (X, Y), method=method)
    filled = ~np.isfinite(z)
    if filled.any():
        z_near = griddata((xp[ok], yp[ok]), zp[ok], (X, Y), method="nearest")
        z = np.where(filled, z_near, z)
    return z, filled


def regrid(z_src: np.ndarray, x_src: np.ndarray, y_src: np.ndarray, xg: np.ndarray, yg: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear-style regridding of a regular raster (handles NaNs via nearest fill)."""
    Xs, Ys = np.meshgrid(x_src, y_src)
    return interpolate_points_to_grid(Xs.ravel(), Ys.ravel(), np.asarray(z_src).ravel(), xg, yg, "linear")


def smooth(z: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Gaussian smoothing (e.g. to remove sounding noise before simulation)."""
    if sigma_cells <= 0:
        return np.asarray(z, dtype=float).copy()
    return gaussian_filter(np.asarray(z, dtype=float), sigma_cells, mode="nearest")


def to_elevation(values: np.ndarray, positive: str) -> np.ndarray:
    """Convert depths (positive down) to elevations (positive up) when needed."""
    if positive == "up":
        return np.asarray(values, dtype=float)
    if positive == "down":
        return -np.asarray(values, dtype=float)
    raise ValueError("positive must be 'up' or 'down'")
