"""Exner bed-evolution equation in finite-volume form.

    (1 - p) dz_b/dt + div(q) = 0          q = volumetric transport per unit width [m^2/s]

Discretisation (conservative):
    z_b^{n+1} = z_b^n - dt_m / (1 - p) * [ (Q_{i+1/2} - Q_{i-1/2}) / dx + (Q_{j+1/2} - Q_{j-1/2}) / dy ]

Face fluxes Q use first-order UPWINDING: the face takes the transport of the cell
upstream of the face (sign of the mean of the two cell values). Upwinding avoids the
odd-even oscillations a central average produces in bed-evolution problems.

Because every interior face flux leaves one cell and enters its neighbour, the total
sediment volume changes only through the open boundaries (exact up to round-off).

Bed-slope (gravity) term, evaluated with a compact two-point difference at each face:
    Q_face += - alpha_bs * 0.5 (|q0|_L + |q0|_R) * (z_R - z_L) / dx
This is the vector form q = q0 - alpha_bs |q0| grad z_b. Its along-flow part equals the
(1 - 1.6 tan beta) correction of Soulsby (1997) for alpha_bs = 1.6; it is diffusive and
therefore also damps grid-scale (checkerboard) bed oscillations.

Faces touching an INACTIVE cell carry zero flux. Inactive = solid (non-erodible
land/breakwater) or too shallow for transport (h < min depth). Blocking faces to dry
cells prevents sediment from accumulating without limit in cells that can never
export it again.
Open boundaries ("equilibrium"): the boundary face carries the adjacent cell's normal
transport (zero-gradient), so the boundary cell neither gains nor loses sediment
purely because of the boundary. Walls carry zero flux.

dt_m = MORFAC * dt is the morphological time step (Roelvink 2006).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SedimentFaceFluxes:
    qx_face: np.ndarray   # (ny, nx+1) [m^2/s]
    qy_face: np.ndarray   # (ny+1, nx) [m^2/s]


def upwind_face_fluxes(qx: np.ndarray, qy: np.ndarray, inactive: np.ndarray,
                       open_sides: dict[str, bool], z_b: np.ndarray | None = None,
                       slope_coef: float = 0.0, dx: float = 1.0, dy: float = 1.0) -> SedimentFaceFluxes:
    """Upwinded face transport with blocking of inactive cells and boundary treatment.

    ``inactive`` : bool mask of cells that may not exchange sediment (solid or dry).
    ``open_sides`` maps 'west'/'east'/'south'/'north' to True when sediment may cross.
    ``z_b``, ``slope_coef`` (alpha_bs [-]), ``dx``, ``dy`` [m] enable the bed-slope term.
    """
    solid = inactive
    ny, nx = qx.shape
    fx = np.zeros((ny, nx + 1))
    fy = np.zeros((ny + 1, nx))

    qL, qR = qx[:, :-1], qx[:, 1:]
    fx[:, 1:-1] = np.where(0.5 * (qL + qR) >= 0.0, qL, qR)
    if z_b is not None and slope_coef > 0:
        qmag = np.hypot(qx, qy)
        fx[:, 1:-1] -= slope_coef * 0.5 * (qmag[:, :-1] + qmag[:, 1:]) * (z_b[:, 1:] - z_b[:, :-1]) / dx
    blocked_x = solid[:, :-1] | solid[:, 1:]
    fx[:, 1:-1][blocked_x] = 0.0

    qB, qT = qy[:-1, :], qy[1:, :]
    fy[1:-1, :] = np.where(0.5 * (qB + qT) >= 0.0, qB, qT)
    if z_b is not None and slope_coef > 0:
        fy[1:-1, :] -= slope_coef * 0.5 * (qmag[:-1, :] + qmag[1:, :]) * (z_b[1:, :] - z_b[:-1, :]) / dy
    blocked_y = solid[:-1, :] | solid[1:, :]
    fy[1:-1, :][blocked_y] = 0.0

    if open_sides.get("west", False):
        fx[:, 0] = np.where(solid[:, 0], 0.0, qx[:, 0])
    if open_sides.get("east", False):
        fx[:, -1] = np.where(solid[:, -1], 0.0, qx[:, -1])
    if open_sides.get("south", False):
        fy[0, :] = np.where(solid[0, :], 0.0, qy[0, :])
    if open_sides.get("north", False):
        fy[-1, :] = np.where(solid[-1, :], 0.0, qy[-1, :])
    return SedimentFaceFluxes(fx, fy)


def flux_divergence(ff: SedimentFaceFluxes, dx: float, dy: float) -> np.ndarray:
    """div(q) at cell centres [m/s]."""
    return (ff.qx_face[:, 1:] - ff.qx_face[:, :-1]) / dx + (ff.qy_face[1:, :] - ff.qy_face[:-1, :]) / dy


def exner_bed_change(ff: SedimentFaceFluxes, dx: float, dy: float, dt_morph: float, porosity: float,
                     solid: np.ndarray) -> np.ndarray:
    """Bed elevation change dz_b over ``dt_morph`` seconds [m] (positive = deposition)."""
    if not 0 <= porosity < 1:
        raise ValueError("porosity must be in [0, 1)")
    if dt_morph < 0:
        raise ValueError("morphological timestep must be non-negative")
    dz = -dt_morph / (1.0 - porosity) * flux_divergence(ff, dx, dy)
    dz[solid] = 0.0
    return dz


def boundary_sediment_inflow(ff: SedimentFaceFluxes, dx: float, dy: float) -> float:
    """Net solid-sediment volume flow INTO the domain [m^3/s] (grains only, no pores)."""
    west = ff.qx_face[:, 0].sum() * dy
    east = -ff.qx_face[:, -1].sum() * dy
    south = ff.qy_face[0, :].sum() * dx
    north = -ff.qy_face[-1, :].sum() * dx
    return float(west + east + south + north)


@dataclass
class SedimentBudget:
    """Bookkeeping of bed volume (including pores) [m^3]."""

    porosity: float
    boundary_inflow_solid: float = 0.0   # cumulative grain volume entering [m^3]
    bed_volume_change: float = 0.0       # cumulative sum(dz * A) [m^3]
    suspended_change_solid: float = 0.0  # cumulative change of grains held in suspension [m^3]

    def error(self) -> float:
        """Mass-balance error expressed as grain volume [m^3]: should be ~0."""
        return (self.bed_volume_change * (1.0 - self.porosity) + self.suspended_change_solid
                - self.boundary_inflow_solid)
