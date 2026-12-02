"""Optional depth-averaged suspended-sediment transport (advection + bed exchange).

Conservative variable: C = h c  [m]  (grain volume per unit plan area held in suspension)

    d(hc)/dt + div(c * q_w) = E - D          q_w = water unit discharge (from the hydro fluxes)
    (1 - p) dz_b/dt = D - E   (+ bed-load Exner term, handled in exner.py)

E = w_s c_eq (erosion.py), D = w_s alpha c (deposition.py).

Advection uses the SAME face water fluxes as the hydrodynamic solver with an upwind
concentration, so suspended sediment is conserved exactly in a closed domain.
Exchange is integrated point-implicitly in c for stability:
    c^{n+1} = (C* + dt w_s c_eq) / (h + dt w_s alpha)
Horizontal diffusion is neglected (numerical diffusion of the first-order scheme is
larger than physical dispersion at this resolution).

When enabled, the bed-load part of Soulsby-van Rijn (A_sb) is used in the Exner term
and the suspended part (A_ss) is represented by this module, to avoid double counting.
"""

from __future__ import annotations

import numpy as np

from ..physics.hydrodynamics import FaceFluxes


class SuspendedSedimentModel:
    """Depth-averaged suspended sediment carried by the hydrodynamic mass fluxes."""

    def __init__(self, shape: tuple[int, int], settling_velocity: float, near_bed_factor: float = 1.0,
                 inflow_concentration: float = 0.0):
        if settling_velocity <= 0:
            raise ValueError("Settling velocity must be positive")
        self.hc = np.zeros(shape)               # [m]
        self.ws = settling_velocity
        self.alpha = near_bed_factor
        self.c_in = inflow_concentration        # concentration of inflowing water [-]

    def concentration(self, h: np.ndarray, h_dry: float) -> np.ndarray:
        wet = h > h_dry
        return np.where(wet, self.hc / np.where(wet, h, 1.0), 0.0)

    def step(self, h_old: np.ndarray, h_new: np.ndarray, fl: FaceFluxes, c_eq: np.ndarray, dt: float,
             dx: float, dy: float, solid: np.ndarray, h_dry: float) -> tuple[np.ndarray, float]:
        """Advance one hydrodynamic step.

        Returns
        -------
        bed_exchange : (D - E) * dt per cell [m of grains]; positive = net deposition
        boundary_inflow : grain volume entering through open boundaries [m^3]
        """
        c = self.concentration(h_old, h_dry)
        # --- x faces
        # ghost concentrations: inflowing water carries c_in, outflow is zero-gradient
        cL = np.concatenate([c[:, :1], c], axis=1)
        cR = np.concatenate([c, c[:, -1:]], axis=1)
        cR[:, -1] = np.where(fl.fx_h[:, -1] < 0, self.c_in, c[:, -1])
        cL[:, 0] = np.where(fl.fx_h[:, 0] > 0, self.c_in, c[:, 0])
        fx = fl.fx_h * np.where(fl.fx_h >= 0, cL, cR)
        # --- y faces
        cB = np.concatenate([c[:1, :], c], axis=0)
        cT = np.concatenate([c, c[-1:, :]], axis=0)
        cB[0, :] = np.where(fl.fy_h[0, :] > 0, self.c_in, c[0, :])
        cT[-1, :] = np.where(fl.fy_h[-1, :] < 0, self.c_in, c[-1, :])
        fy = fl.fy_h * np.where(fl.fy_h >= 0, cB, cT)

        hc_star = self.hc - dt / dx * (fx[:, 1:] - fx[:, :-1]) - dt / dy * (fy[1:, :] - fy[:-1, :])
        hc_star = np.maximum(hc_star, 0.0)
        inflow = float(dt * ((fx[:, 0].sum() - fx[:, -1].sum()) * dy + (fy[0, :].sum() - fy[-1, :].sum()) * dx))

        wet = (h_new > h_dry) & ~solid
        denom = np.where(wet, h_new + dt * self.ws * self.alpha, 1.0)
        c_new = np.where(wet, (hc_star + dt * self.ws * c_eq) / denom, 0.0)
        hc_new = np.where(wet, c_new * h_new, 0.0)
        # grains removed from water column by drying cells are deposited on the bed
        exchange = hc_star - hc_new          # = (D - E) dt  (+ stranded sediment in drying cells)
        self.hc = hc_new
        return exchange, inflow

    def total_suspended_volume(self, cell_area: float) -> float:
        """Grain volume in suspension [m^3]."""
        return float(self.hc.sum() * cell_area)
