"""Sediment transport formulations and the transport vector field.

All transport rates are VOLUMETRIC per unit width, q [m^2/s] (m^3 of solid grains per
second per metre width, excluding pores). The Exner equation divides by (1 - p).

1. Soulsby-van Rijn total load (Soulsby 1997, "Dynamics of Marine Sands", sec. 9):
       q_t = A_s U [ (U^2 + 0.018 U_rms^2 / C_D)^0.5 - U_cr ]^2.4 (1 - 1.6 tan(beta))
       A_s  = A_sb + A_ss
       A_sb = 0.005 h (d50/h)^1.2 / [(s-1) g d50]^1.2          (bed-load part)
       A_ss = 0.012 d50 D*^-0.6 / [(s-1) g d50]^1.2             (suspended part)
       C_D  = [0.40 / (ln(h/z0) - 1)]^2, z0 = 0.006 m
       U_cr = 0.19 d50^0.1 log10(4h/d90)    for 0.1 <= d50 <= 0.5 mm
       U_cr = 8.5  d50^0.6 log10(4h/d90)    for 0.5 <  d50 <= 2 mm
   Intended for sand (d50 0.1-2 mm) under combined waves and a current; it assumes the
   transport is in local equilibrium with the flow (no spatial/temporal lag), so the
   suspended part is treated as if it responded instantly.

2. Meyer-Peter & Mueller (1948) bed load as corrected by Wong & Parker (2006):
       q_b = 3.97 (theta - 0.0495)^1.5 sqrt((s-1) g d50^3)
   Derived for steady unidirectional flow over sand-gravel beds; here theta uses the
   wave-cycle-mean combined skin stress tau_m. Bed load ONLY - it ignores suspension,
   so it is used only as an alternative for sensitivity comparison.

Transport direction follows the depth-averaged current (waves are assumed symmetric
and only stir sediment). The bed-slope (gravity) effect is NOT applied here: it is
added at the cell faces in ``exner.upwind_face_fluxes`` in the vector form
    q = q0 - alpha_bs |q0| grad(z_b)
whose along-flow component equals Soulsby's (1 - 1.6 tan(beta)) factor with
alpha_bs = 1.6, and which also moves sediment down transverse slopes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..physics.wave_model import WaveField
from .properties import SedimentProperties
from .shear_stress import (combined_shear_stress, current_shear_stress, wave_current_angle,
                           wave_shear_stress)

FORMULAS = ("soulsby_van_rijn", "mpm_wong_parker")


@dataclass
class TransportField:
    """Transport and stress diagnostics on the grid (arrays (ny, nx))."""

    qx: np.ndarray          # transport vector x-component [m^2/s]
    qy: np.ndarray          # transport vector y-component [m^2/s]
    tau_c: np.ndarray       # current skin stress [Pa]
    tau_w: np.ndarray       # wave skin stress amplitude [Pa]
    tau_m: np.ndarray       # mean combined stress [Pa]
    tau_max: np.ndarray     # maximum combined stress [Pa]
    theta_max: np.ndarray   # Shields parameter based on tau_max [-]
    mobile: np.ndarray      # bool, theta_max > theta_cr (threshold of motion exceeded)
    active: np.ndarray | None = None   # bool, cells where transport is computed (wet, non-solid)
    q_suspended_eq: np.ndarray | None = None   # SvR suspended part magnitude [m^2/s]

    @property
    def magnitude(self) -> np.ndarray:
        return np.hypot(self.qx, self.qy)


def svr_critical_velocity(d50: float, d90: float, h: np.ndarray) -> np.ndarray:
    """Critical depth-averaged velocity U_cr [m/s] (van Rijn 1984 via Soulsby 1997)."""
    hh = np.maximum(np.asarray(h, dtype=float), d90)  # log argument must exceed 1/4
    d = min(max(d50, 1.0e-4), 2.0e-3)                  # formula range 0.1-2 mm (clipped)
    if d <= 5.0e-4:
        return 0.19 * d ** 0.1 * np.log10(4.0 * hh / d90)
    return 8.5 * d ** 0.6 * np.log10(4.0 * hh / d90)


def soulsby_van_rijn(h: np.ndarray, speed: np.ndarray, u_rms: np.ndarray, sed: SedimentProperties,
                     z0: float = 0.006, split: bool = False, ucr_factor: float = 1.0):
    """Soulsby-van Rijn total load magnitude [m^2/s] (without slope factor).

    ``ucr_factor`` scales U_cr (sensitivity studies; tau_cr ~ U_cr^2, so a factor f on
    theta_cr corresponds to sqrt(f) on U_cr). If ``split`` is True returns
    (q_total, q_bed_part, q_suspended_part).
    """
    h = np.maximum(np.asarray(h, dtype=float), 1e-3)
    U = np.asarray(speed, dtype=float)
    urms = np.asarray(u_rms, dtype=float)
    denom = ((sed.s - 1.0) * sed.g * sed.d50) ** 1.2
    a_sb = 0.005 * h * (sed.d50 / h) ** 1.2 / denom
    a_ss = 0.012 * sed.d50 * sed.d_star ** (-0.6) / denom
    cd = (0.40 / (np.log(np.maximum(h, 3.0 * z0 * np.e) / z0) - 1.0)) ** 2
    u_cr = svr_critical_velocity(sed.d50, sed.d90, h) * ucr_factor
    stir = np.sqrt(U ** 2 + 0.018 / cd * urms ** 2)
    excess = np.maximum(stir - u_cr, 0.0) ** 2.4
    q_b = a_sb * U * excess
    q_s = a_ss * U * excess
    if split:
        return q_b + q_s, q_b, q_s
    return q_b + q_s


def mpm_wong_parker(theta: np.ndarray, sed: SedimentProperties) -> np.ndarray:
    """Bed-load magnitude [m^2/s] from MPM corrected by Wong & Parker (2006)."""
    theta_c = 0.0495 * sed.theta_cr_factor
    excess = np.maximum(np.asarray(theta) - theta_c, 0.0)
    return 3.97 * excess ** 1.5 * np.sqrt((sed.s - 1.0) * sed.g * sed.d50 ** 3)


def compute_transport(h: np.ndarray, u: np.ndarray, v: np.ndarray, z_b: np.ndarray, waves: WaveField | None,
                      sed: SedimentProperties, dx: float, dy: float, formula: str = "soulsby_van_rijn",
                      rho: float = 1025.0, min_depth: float = 0.1,
                      svr_z0: float = 0.006, solid: np.ndarray | None = None) -> TransportField:
    """Compute the (flat-bed) transport vector field and stress diagnostics.

    ``z_b``, ``dx`` and ``dy`` are accepted for interface stability; the slope effect is
    applied at faces by the Exner module.
    """
    if formula not in FORMULAS:
        raise ValueError(f"Unknown transport formula '{formula}', use one of {FORMULAS}")
    speed = np.hypot(u, v)
    active = h > min_depth
    if solid is not None:
        active &= ~solid

    tau_c = np.where(active, current_shear_stress(h, speed, sed.z0_grain, rho), 0.0)
    if waves is not None:
        tau_w = np.where(active, wave_shear_stress(waves.u_orbital, waves.tp, sed.z0_grain, rho), 0.0)
        phi = wave_current_angle(u, v, waves.direction_deg)
        u_rms = waves.u_rms
    else:
        tau_w = np.zeros_like(h)
        phi = np.zeros_like(h)
        u_rms = np.zeros_like(h)
    tau_m, tau_max = combined_shear_stress(tau_c, tau_w, phi)
    theta_max = sed.shields(tau_max)
    mobile = active & (theta_max > sed.theta_cr)

    q_susp = None
    if formula == "soulsby_van_rijn":
        q_tot, _, q_susp = soulsby_van_rijn(h, speed, u_rms, sed, z0=svr_z0, split=True,
                                            ucr_factor=float(np.sqrt(sed.theta_cr_factor)))
        mag = q_tot
    else:
        mag = mpm_wong_parker(sed.shields(tau_m), sed)

    mag = np.where(active, mag, 0.0)
    safe = np.where(speed > 0, speed, 1.0)
    qx = np.where(speed > 0, mag * u / safe, 0.0)
    qy = np.where(speed > 0, mag * v / safe, 0.0)
    if q_susp is not None:
        q_susp = np.where(active, q_susp, 0.0)
    return TransportField(qx=qx, qy=qy, tau_c=tau_c, tau_w=tau_w, tau_m=tau_m, tau_max=tau_max,
                          theta_max=theta_max, mobile=mobile, active=active,
                          q_suspended_eq=q_susp)

