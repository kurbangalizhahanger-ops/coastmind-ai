"""Bottom friction (Manning) for the hydrodynamic momentum equations.

Momentum sink (per unit area, conservative form):
    S_f = - g n^2 |U| U / h^(1/3)           [m^2/s^2]
Written in terms of the discharge q = hU:
    d q / dt = - (g n^2 |U| / h^(4/3)) q

The term is integrated point-implicitly (unconditionally stable, never reverses flow):
    q^{n+1} = q* / (1 + dt g n^2 |U*| / h^(4/3))
"""

from __future__ import annotations

import numpy as np


def manning_implicit_factor(h: np.ndarray, u: np.ndarray, v: np.ndarray, n: float | np.ndarray,
                            dt: float, g: float, h_dry: float) -> np.ndarray:
    """Divisor applied to (hu, hv) for a point-implicit Manning friction step [-]."""
    if np.any(np.asarray(n) < 0):
        raise ValueError("Manning n must be non-negative")
    speed = np.sqrt(u * u + v * v)
    wet = h > h_dry
    safe_h = np.where(wet, h, 1.0)
    coef = np.where(wet, g * np.asarray(n) ** 2 * speed / safe_h ** (4.0 / 3.0), 0.0)
    return 1.0 + dt * coef


def manning_bed_shear_stress(h: np.ndarray, u: np.ndarray, v: np.ndarray, n: float | np.ndarray,
                             rho: float, g: float, h_dry: float) -> np.ndarray:
    """Total (form + skin) bed shear stress magnitude from Manning [Pa = N/m^2].

    tau = rho g n^2 |U|^2 / h^(1/3)
    """
    wet = h > h_dry
    safe_h = np.where(wet, h, 1.0)
    return np.where(wet, rho * g * np.asarray(n) ** 2 * (u * u + v * v) / safe_h ** (1.0 / 3.0), 0.0)
