"""Wind forcing of the depth-averaged momentum equations.

Surface stress (quadratic drag law):
    tau_w = rho_air * C_d * |W10| * W10           [Pa]
Drag coefficient (Wu, 1982, J. Geophys. Res. 87(C12), 9704-9706):
    C_d = (0.8 + 0.065 * |W10|) * 1e-3            [-], |W10| in m/s
Momentum source in the conservative equations:
    d(hU)/dt += tau_w / rho_water                 [m^2/s^2]

Assumptions: spatially uniform wind, no sheltering by land, no wave-age dependence.
"""

from __future__ import annotations

import numpy as np


def drag_coefficient_wu1982(wind_speed: float | np.ndarray) -> float | np.ndarray:
    """Wind drag coefficient C_d [-] for 10-m wind speed [m/s]."""
    w = np.asarray(wind_speed, dtype=float)
    if np.any(w < 0):
        raise ValueError("Wind speed must be non-negative")
    cd = (0.8 + 0.065 * w) * 1e-3
    return float(cd) if cd.ndim == 0 else cd


def wind_stress(wind_speed: float, wind_direction_deg: float, rho_air: float) -> tuple[float, float]:
    """Wind stress components (tau_x, tau_y) [Pa].

    ``wind_direction_deg`` is the direction the wind blows TOWARD, counter-clockwise from +x.
    """
    cd = drag_coefficient_wu1982(wind_speed)
    th = np.deg2rad(wind_direction_deg)
    mag = rho_air * cd * wind_speed ** 2
    return float(mag * np.cos(th)), float(mag * np.sin(th))


def wind_momentum_source(wind_speed: float, wind_direction_deg: float, rho_air: float,
                         rho_water: float) -> tuple[float, float]:
    """Kinematic wind source for d(hu)/dt, d(hv)/dt [m^2/s^2]."""
    tx, ty = wind_stress(wind_speed, wind_direction_deg, rho_air)
    return tx / rho_water, ty / rho_water
