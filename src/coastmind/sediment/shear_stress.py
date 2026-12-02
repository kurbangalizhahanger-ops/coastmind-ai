"""Bed shear stresses under currents, waves and combined flow (Soulsby, 1997).

Skin (grain-related) stresses are used for sediment mobility, while the
hydrodynamic solver uses Manning's n (total resistance). This separation is
standard practice: form drag from ripples/bedforms does not move grains.

Current:   tau_c = rho C_D |U|^2,  C_D = [kappa / (ln(h / z0) - 1)]^2      (log profile)
Waves:     tau_w = 0.5 rho f_w U_w^2,  f_w = 1.39 (A / z0)^(-0.52),  A = U_w T / (2 pi)
Combined (Soulsby 1995 "DATA2" fit, as given in Soulsby 1997):
    tau_m   = tau_c [1 + 1.2 (tau_w / (tau_c + tau_w))^3.2]          (wave-cycle mean)
    tau_max = sqrt((tau_m + tau_w |cos phi|)^2 + (tau_w sin phi)^2)  (maximum)
phi = angle between current and wave propagation directions.
"""

from __future__ import annotations

import numpy as np

KAPPA = 0.40  # von Karman constant [-]


def current_drag_coefficient(h: np.ndarray, z0: float, min_depth: float = 0.05) -> np.ndarray:
    """Depth-averaged log-law drag coefficient C_D [-]."""
    hh = np.maximum(np.asarray(h, dtype=float), max(min_depth, 3.0 * z0 * np.e))
    return (KAPPA / (np.log(hh / z0) - 1.0)) ** 2


def current_shear_stress(h: np.ndarray, speed: np.ndarray, z0: float, rho: float) -> np.ndarray:
    """Skin shear stress due to the depth-averaged current [Pa]."""
    return rho * current_drag_coefficient(h, z0) * np.asarray(speed) ** 2


def wave_friction_factor(u_orbital: np.ndarray, period: float, z0: float) -> np.ndarray:
    """Rough-turbulent wave friction factor f_w = 1.39 (A/z0)^-0.52 (Soulsby 1997) [-]."""
    amp = np.asarray(u_orbital) * period / (2.0 * np.pi)
    amp = np.maximum(amp, 1e-6)
    return 1.39 * (amp / z0) ** (-0.52)


def wave_shear_stress(u_orbital: np.ndarray, period: float, z0: float, rho: float) -> np.ndarray:
    """Amplitude of the oscillatory wave bed shear stress [Pa]."""
    uw = np.asarray(u_orbital, dtype=float)
    if period <= 0:
        return np.zeros_like(uw)
    return np.where(uw > 0, 0.5 * rho * wave_friction_factor(uw, period, z0) * uw ** 2, 0.0)


def combined_shear_stress(tau_c: np.ndarray, tau_w: np.ndarray, phi: np.ndarray
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Mean and maximum combined wave-current stress (tau_m, tau_max) [Pa]."""
    tc = np.asarray(tau_c, dtype=float)
    tw = np.asarray(tau_w, dtype=float)
    denom = np.where(tc + tw > 0, tc + tw, 1.0)
    tau_m = tc * (1.0 + 1.2 * (tw / denom) ** 3.2)
    tau_max = np.sqrt((tau_m + tw * np.abs(np.cos(phi))) ** 2 + (tw * np.sin(phi)) ** 2)
    return tau_m, tau_max


def wave_current_angle(u: np.ndarray, v: np.ndarray, wave_direction_deg: float) -> np.ndarray:
    """Angle phi between current direction and wave direction [rad]."""
    cur = np.arctan2(v, u)
    return cur - np.deg2rad(wave_direction_deg)
