"""Deposition: settling flux for the suspended-load extension and deposition diagnostics.

Deposition flux of suspended grains:
    D = w_s * c_b,   c_b = alpha * c     [m/s]
with c the depth-averaged volumetric concentration and alpha >= 1 a near-bed
concentration factor (alpha = 1 assumes a uniform profile; real profiles are
bottom-heavy, so alpha = 1 under-estimates deposition - a documented simplification).
"""

from __future__ import annotations

import numpy as np


def deposition_rate(c: np.ndarray, settling_velocity: float, near_bed_factor: float = 1.0) -> np.ndarray:
    """Deposition flux D = w_s * alpha * c [m/s]."""
    if settling_velocity <= 0 or near_bed_factor <= 0:
        raise ValueError("Settling velocity and near-bed factor must be positive")
    return settling_velocity * near_bed_factor * np.maximum(np.asarray(c), 0.0)


def deposition_map(dz: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Deposition thickness [m] where bed rose by more than ``threshold``."""
    return np.where(dz > threshold, dz, 0.0)


def deposited_volume(dz: np.ndarray, cell_area: float, mask: np.ndarray | None = None) -> float:
    """Total bed volume gained (positive changes only) [m^3] inside ``mask``."""
    d = np.maximum(dz, 0.0)
    if mask is not None:
        d = d[mask]
    return float(d.sum() * cell_area)


def eroded_volume(dz: np.ndarray, cell_area: float, mask: np.ndarray | None = None) -> float:
    """Total bed volume lost (negative changes) [m^3, returned positive] inside ``mask``."""
    e = np.maximum(-dz, 0.0)
    if mask is not None:
        e = e[mask]
    return float(e.sum() * cell_area)
