"""Erosion: pick-up rate for the suspended-load extension and erosion diagnostics.

Pick-up (entrainment) rate for non-cohesive sediment, written in the common
"equilibrium concentration" form:
    E = w_s * c_eq        [m/s]  (grain volume per unit bed area per unit time)
where c_eq [-] is the depth-averaged volumetric concentration that the flow could carry
in equilibrium. Here c_eq is derived from the Soulsby-van Rijn suspended-load part:
    c_eq = q_s,eq / (|U| h)
At equilibrium (c = c_eq) erosion balances deposition (see deposition.py).
"""

from __future__ import annotations

import numpy as np


def equilibrium_concentration(q_suspended_eq: np.ndarray, h: np.ndarray, speed: np.ndarray,
                              min_depth: float = 0.1, c_max: float = 0.05) -> np.ndarray:
    """Equilibrium depth-averaged volumetric concentration c_eq [-] (capped at ``c_max``)."""
    flux_capacity = np.asarray(h) * np.asarray(speed)
    ok = (np.asarray(h) > min_depth) & (flux_capacity > 1e-8)
    safe = np.where(ok, flux_capacity, 1.0)
    return np.clip(np.where(ok, q_suspended_eq / safe, 0.0), 0.0, c_max)


def pickup_rate(c_eq: np.ndarray, settling_velocity: float) -> np.ndarray:
    """Erosion (pick-up) flux E = w_s c_eq [m/s]."""
    if settling_velocity <= 0:
        raise ValueError("Settling velocity must be positive")
    return settling_velocity * np.asarray(c_eq)


def erosion_map(dz: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Erosion depth [m, positive numbers] where bed lowered by more than ``threshold``."""
    return np.where(dz < -threshold, -dz, 0.0)


def classify_bed_change(dz: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """-1 = erosion, 0 = no significant change (|dz| <= threshold), +1 = deposition."""
    out = np.zeros(dz.shape, dtype=int)
    out[dz > threshold] = 1
    out[dz < -threshold] = -1
    return out
