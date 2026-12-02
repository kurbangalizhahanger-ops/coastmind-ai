"""Hydrodynamic state in conservative variables.

Conservative variables (per unit plan area):
    h   water depth [m]
    hu  x unit discharge (depth x velocity) [m^2/s]
    hv  y unit discharge [m^2/s]
Derived:
    eta = h + z_b   free-surface elevation [m, MODEL_MSL]
    u = hu/h, v = hv/h   depth-averaged velocity [m/s] (0 in dry cells)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class NumericalInstabilityError(RuntimeError):
    """Raised when the state becomes non-physical (NaN, negative depth, runaway velocity)."""


@dataclass
class HydroState:
    h: np.ndarray
    hu: np.ndarray
    hv: np.ndarray
    t: float = 0.0

    def copy(self) -> "HydroState":
        return HydroState(self.h.copy(), self.hu.copy(), self.hv.copy(), self.t)

    def velocities(self, h_dry: float) -> tuple[np.ndarray, np.ndarray]:
        """Depth-averaged velocity (u, v) [m/s]; zero where h <= h_dry (desingularisation)."""
        wet = self.h > h_dry
        safe_h = np.where(wet, self.h, 1.0)
        u = np.where(wet, self.hu / safe_h, 0.0)
        v = np.where(wet, self.hv / safe_h, 0.0)
        return u, v

    def eta(self, z_b: np.ndarray) -> np.ndarray:
        """Free-surface elevation eta = h + z_b [m]."""
        return self.h + z_b

    def total_volume(self, cell_area: float, mask: np.ndarray | None = None) -> float:
        """Water volume [m^3] (optionally restricted to ``mask``)."""
        h = self.h if mask is None else self.h[mask]
        return float(h.sum() * cell_area)

    def validate(self, h_dry: float, max_velocity: float) -> None:
        """Raise :class:`NumericalInstabilityError` if the state is non-physical."""
        for name, arr in (("h", self.h), ("hu", self.hu), ("hv", self.hv)):
            if not np.all(np.isfinite(arr)):
                raise NumericalInstabilityError(f"Non-finite values in {name} at t={self.t:.1f} s")
        if np.any(self.h < 0):
            raise NumericalInstabilityError(f"Negative water depth (min {self.h.min():.3e} m) at t={self.t:.1f} s")
        u, v = self.velocities(h_dry)
        vmax = float(np.sqrt(u * u + v * v).max())
        if vmax > max_velocity:
            raise NumericalInstabilityError(
                f"Velocity {vmax:.2f} m/s exceeds sanity limit {max_velocity} m/s at t={self.t:.1f} s")


def still_water_state(z_b: np.ndarray, eta0: float, solid: np.ndarray | None = None) -> HydroState:
    """Lake-at-rest initial condition: eta = eta0 where the bed is below eta0, u = v = 0."""
    h = np.maximum(eta0 - z_b, 0.0)
    if solid is not None:
        h = np.where(solid, 0.0, h)
    return HydroState(h=h, hu=np.zeros_like(h), hv=np.zeros_like(h), t=0.0)
