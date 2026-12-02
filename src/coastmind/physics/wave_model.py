"""Simplified, parametric wave field (NOT a wave-propagation model).

What is computed
----------------
For prescribed offshore significant wave height Hs0 [m], peak period Tp [s] and
direction, each wet cell gets:

1. wavenumber k from the linear dispersion relation  omega^2 = g k tanh(k h)
   (solved with Newton iterations);
2. linear shoaling coefficient Ks = sqrt(cg_deep / cg_local)  (normal incidence,
   no refraction);
3. depth-limited breaking cap  Hs <= gamma * h;
4. an assumed sheltering coefficient inside the harbour basin (not computed by
   diffraction theory);
5. near-bed orbital velocity amplitude (linear theory)
        U_w = pi * Hs / (Tp * sinh(k h))     [m/s]
   and the r.m.s. value U_rms = U_w / sqrt(2) used by Soulsby-van Rijn.

Depth smoothing: waves respond to the bathymetry over roughly one wavelength, not to a
single grid cell. The depth used by the wave field is therefore smoothed with a
Gaussian kernel of length ``smoothing_length_m`` (normalised convolution over wet
cells). Without this, depth-limited wave stirring creates a cell-scale positive
feedback (deeper cell -> higher waves -> more transport) that drives grid-scale bed
oscillations in the surf zone.

What is NOT computed
--------------------
Refraction, diffraction, wave-current interaction, wave growth, breaking dissipation,
radiation-stress-driven setup or longshore currents. In this version waves affect
the system only by increasing bed shear stress (sediment stirring).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


def solve_wavenumber(period: float, depth: np.ndarray, g: float = 9.81, tol: float = 1e-10,
                     max_iter: int = 50) -> np.ndarray:
    """Wavenumber k [rad/m] satisfying omega^2 = g k tanh(k h) (Newton's method).

    Cells with depth <= 0 return k = nan.
    """
    if period <= 0:
        raise ValueError("Wave period must be positive")
    h = np.asarray(depth, dtype=float)
    omega = 2.0 * np.pi / period
    valid = h > 0
    hv = np.where(valid, h, 1.0)
    k0 = omega ** 2 / g
    # initial guess: shallow/deep blend (always positive)
    k = np.maximum(k0 / np.sqrt(np.tanh(k0 * hv)), 1e-12)
    for _ in range(max_iter):
        th = np.tanh(k * hv)
        f = g * k * th - omega ** 2
        df = g * th + g * k * hv * (1.0 - th ** 2)
        step = f / df
        k = np.maximum(k - step, 1e-12)
        if np.max(np.abs(step / k)) < tol:
            break
    return np.where(valid, k, np.nan)


def group_velocity(k: np.ndarray, depth: np.ndarray, period: float) -> np.ndarray:
    """Linear-theory group velocity cg = n c [m/s]."""
    omega = 2.0 * np.pi / period
    kh = k * depth
    c = omega / k
    n = 0.5 * (1.0 + 2.0 * kh / np.sinh(2.0 * kh))
    return n * c


def smooth_depth(depth: np.ndarray, length_m: float, dx: float, dy: float, wet: np.ndarray) -> np.ndarray:
    """Gaussian-smoothed depth over wet cells (normalised convolution) [m]."""
    if length_m <= 0:
        return np.asarray(depth, dtype=float)
    sigma = (length_m / dy, length_m / dx)
    w = wet.astype(float)
    num = gaussian_filter(np.where(wet, depth, 0.0), sigma, mode="nearest")
    den = gaussian_filter(w, sigma, mode="nearest")
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    return np.where(wet, out, depth)


@dataclass
class WaveField:
    """Local wave conditions on the grid (arrays shape (ny, nx))."""

    hs: np.ndarray        # local significant wave height [m]
    tp: float             # peak period [s]
    direction_deg: float  # propagation direction, CCW from +x [deg]
    u_orbital: np.ndarray # near-bed orbital velocity amplitude U_w [m/s]
    u_rms: np.ndarray     # r.m.s. orbital velocity [m/s]
    k: np.ndarray         # wavenumber [rad/m]


def compute_wave_field(depth: np.ndarray, hs0: float, tp: float, direction_deg: float,
                       gamma: float, shelter_mask: np.ndarray | None, shelter_coef: float,
                       g: float = 9.81, apply_shoaling: bool = True, min_depth: float = 0.05,
                       smoothing_length_m: float = 0.0, dx: float = 1.0, dy: float = 1.0) -> WaveField:
    """Parametric local wave field for offshore (Hs0, Tp, direction)."""
    if hs0 < 0:
        raise ValueError("Wave height must be non-negative")
    if not 0 < gamma <= 1.0:
        raise ValueError("Breaking index gamma must be in (0, 1]")
    h = np.asarray(depth, dtype=float)
    wet = h > min_depth
    zeros = np.zeros_like(h)
    if hs0 == 0 or tp <= 0:
        return WaveField(zeros, max(tp, 0.0), direction_deg, zeros.copy(), zeros.copy(), np.full_like(h, np.nan))

    h = smooth_depth(h, smoothing_length_m, dx, dy, wet)
    hw = np.where(wet, np.maximum(h, min_depth), min_depth)
    k = solve_wavenumber(tp, hw, g)
    if apply_shoaling:
        cg = group_velocity(k, hw, tp)
        cg_deep = 0.5 * g * tp / (2.0 * np.pi)
        ks = np.sqrt(cg_deep / cg)
    else:
        ks = np.ones_like(h)
    hs = hs0 * ks
    if shelter_mask is not None:
        hs = np.where(shelter_mask, hs * shelter_coef, hs)
    hs = np.minimum(hs, gamma * hw)
    hs = np.where(wet, hs, 0.0)

    kh = np.minimum(k * hw, 50.0)  # avoid overflow of sinh in deep water
    u_w = np.where(wet, np.pi * hs / (tp * np.sinh(kh)), 0.0)
    return WaveField(hs=hs, tp=tp, direction_deg=direction_deg, u_orbital=u_w,
                     u_rms=u_w / np.sqrt(2.0), k=np.where(wet, k, np.nan))
