"""Navigation-depth definitions and dredging constraints.

Vertical quantities (all metres, MODEL_MSL datum, z positive up):
    z_b          bed elevation                         (e.g. -11.6 m)
    eta          water-surface elevation               (e.g. +0.4 m at high tide)
    h = eta - z_b   instantaneous water depth          (e.g. 12.0 m)
    z_CD         chart datum elevation = -CD_below_MSL (e.g. -1.0 m; lowest-tide reference)
    d_CD = z_CD - z_b   charted depth below chart datum (e.g. 10.6 m) - used for compliance,
                        because it does not depend on the tide at the time of the survey
    d_req        required (design) navigable depth below chart datum (e.g. 10.5 m)

Deficit for cell i:   s_i = max(0, d_req - d_CD,i)
Volume to restore:    V_i = A_i * s_i            V_total = sum_i V_i
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def charted_depth(z_b: np.ndarray, chart_datum_below_msl: float) -> np.ndarray:
    """Depth below chart datum d_CD = -CD_below_MSL - z_b [m] (positive = water above bed)."""
    if chart_datum_below_msl < 0:
        raise ValueError("chart_datum_below_msl must be >= 0 (CD at or below MSL)")
    return -chart_datum_below_msl - np.asarray(z_b, dtype=float)


def instantaneous_depth(eta: np.ndarray, z_b: np.ndarray) -> np.ndarray:
    """Water depth at the current water level h = eta - z_b [m] (clipped at 0)."""
    return np.maximum(np.asarray(eta) - np.asarray(z_b), 0.0)


def depth_deficit(z_b: np.ndarray, required_depth: float, chart_datum_below_msl: float,
                  nav_mask: np.ndarray) -> np.ndarray:
    """Shortfall s_i = max(0, d_req - d_CD) [m] inside the navigation area, 0 elsewhere."""
    if required_depth <= 0:
        raise ValueError("required_depth must be positive")
    d = charted_depth(z_b, chart_datum_below_msl)
    return np.where(nav_mask, np.maximum(0.0, required_depth - d), 0.0)


def dredge_volume(deficit: np.ndarray, cell_area: float) -> float:
    """V_total = sum_i A_i * deficit_i [m^3]."""
    if cell_area <= 0:
        raise ValueError("cell_area must be positive")
    return float(np.sum(np.maximum(deficit, 0.0)) * cell_area)


@dataclass
class DredgingConstraints:
    """Operational constraints of one maintenance campaign."""

    required_depth: float          # d_req below chart datum [m]
    chart_datum_below_msl: float   # [m]
    max_excavation: float          # max cut per cell [m]
    capacity_m3: float             # dredger capacity for the campaign [m^3]
    budget: float                  # [HCU, hypothetical cost units]
    advance_maintenance: float = 0.0  # extra over-depth [m]
    exclusion_mask: np.ndarray | None = None   # True = dredging prohibited

    def __post_init__(self) -> None:
        for name in ("required_depth", "max_excavation", "capacity_m3", "budget"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.advance_maintenance < 0:
            raise ValueError("advance_maintenance must be >= 0")

    def allowed(self, nav_mask: np.ndarray) -> np.ndarray:
        ok = nav_mask.copy()
        if self.exclusion_mask is not None:
            ok &= ~self.exclusion_mask
        return ok

    def check_plan(self, cut: np.ndarray, nav_mask: np.ndarray, cell_area: float, unit_cost: float,
                   fixed_cost: float, tol: float = 1e-6) -> dict[str, bool]:
        """Verify that a dredge plan (cut depth per cell [m]) satisfies every constraint."""
        vol = float(cut.sum() * cell_area)
        cost = vol * unit_cost + (fixed_cost if vol > 0 else 0.0)
        return {
            "non_negative": bool(np.all(cut >= -tol)),
            "within_max_excavation": bool(np.all(cut <= self.max_excavation + tol)),
            "only_navigation_area": bool(np.all(cut[~nav_mask] <= tol)),
            "respects_exclusion": bool(self.exclusion_mask is None or np.all(cut[self.exclusion_mask] <= tol)),
            "within_capacity": vol <= self.capacity_m3 * (1 + tol),
            "within_budget": cost <= self.budget * (1 + tol),
        }
