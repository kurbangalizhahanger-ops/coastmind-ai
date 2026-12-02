"""Finite-volume discretisation of the 2D depth-averaged shallow-water equations.

Equations (conservative form, U = (u, v)):

    dh/dt   + d(hu)/dx + d(hv)/dy = 0
    d(hu)/dt + d(hu^2 + g h^2/2)/dx + d(huv)/dy = -g h dz_b/dx - g n^2 |U| u / h^(1/3) + F_x
    d(hv)/dt + d(huv)/dx + d(hv^2 + g h^2/2)/dy = -g h dz_b/dy - g n^2 |U| v / h^(1/3) + F_y

(because z_b is fixed during one hydrodynamic step, dh/dt = d(eta)/dt.)

Numerical method
----------------
* Cell-centred finite volumes on a uniform rectangular grid, first order in space.
* Rusanov (local Lax-Friedrichs) numerical flux at every face.
* Hydrostatic reconstruction of Audusse et al. (2004, SIAM J. Sci. Comput. 25(6)):
  the bed-slope source term is folded into the face fluxes so that the lake-at-rest
  state (eta = const, U = 0) is preserved exactly, including at wet/dry fronts, and
  the water depth stays non-negative under the CFL condition below.
* Explicit forward-Euler time stepping (unsplit in x and y).
* Adaptive time step:  dt = CFL / max_cells( a_x/dx + a_y/dy ),
  a_x = |u| + sqrt(g h),  a_y = |v| + sqrt(g h),  with CFL <= 0.5.

The mass flux is the same on both sides of every face, so total water volume changes
only through the domain boundaries (verified in tests/test_conservation.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundaries import BoundarySet, ghost_state


@dataclass
class FaceFluxes:
    """Face fluxes. x-faces have shape (ny, nx+1); y-faces (ny+1, nx)."""

    fx_h: np.ndarray          # mass flux through x-faces [m^2/s]
    fx_n_left: np.ndarray     # normal momentum flux seen by the cell left of the face [m^3/s^2]
    fx_n_right: np.ndarray    # normal momentum flux seen by the cell right of the face
    fx_t: np.ndarray          # tangential momentum flux (h u v) [m^3/s^2]
    fy_h: np.ndarray
    fy_n_left: np.ndarray     # "left" = south side cell
    fy_n_right: np.ndarray    # "right" = north side cell
    fy_t: np.ndarray


def rusanov_hydrostatic_flux(hL, unL, utL, zL, hR, unR, utR, zR, g: float):
    """Rusanov flux with hydrostatic reconstruction at a set of faces.

    Inputs are arrays of left/right cell depth [m], normal and tangential velocity [m/s]
    and bed elevation [m]. Returns (F_h, F_n_left, F_n_right, F_t).
    """
    zf = np.maximum(zL, zR)
    hLs = np.maximum(0.0, hL + zL - zf)
    hRs = np.maximum(0.0, hR + zR - zf)
    qL = hLs * unL
    qR = hRs * unR
    a = np.maximum(np.abs(unL) + np.sqrt(g * hLs), np.abs(unR) + np.sqrt(g * hRs))
    f_h = 0.5 * (qL + qR) - 0.5 * a * (hRs - hLs)
    f_n = 0.5 * (qL * unL + 0.5 * g * hLs ** 2 + qR * unR + 0.5 * g * hRs ** 2) - 0.5 * a * (qR - qL)
    f_t = 0.5 * (qL * utL + qR * utR) - 0.5 * a * (hRs * utR - hLs * utL)
    # well-balancing pressure corrections (Audusse et al. 2004)
    f_n_left = f_n + 0.5 * g * (hL ** 2 - hLs ** 2)
    f_n_right = f_n + 0.5 * g * (hR ** 2 - hRs ** 2)
    return f_h, f_n_left, f_n_right, f_t


def compute_face_fluxes(h, u, v, z, bcs: BoundarySet, t: float, g: float, h_dry: float) -> FaceFluxes:
    """Assemble ghost cells and evaluate fluxes on all x- and y-faces."""
    gw = ghost_state("west", bcs.west, t, h[:, 0], u[:, 0], v[:, 0], z[:, 0], h_dry)
    ge = ghost_state("east", bcs.east, t, h[:, -1], u[:, -1], v[:, -1], z[:, -1], h_dry)
    gs = ghost_state("south", bcs.south, t, h[0, :], u[0, :], v[0, :], z[0, :], h_dry)
    gn = ghost_state("north", bcs.north, t, h[-1, :], u[-1, :], v[-1, :], z[-1, :], h_dry)

    def cat_x(left_ghost, arr, right_ghost):
        lft = np.concatenate([left_ghost[:, None], arr], axis=1)
        rgt = np.concatenate([arr, right_ghost[:, None]], axis=1)
        return lft, rgt

    def cat_y(bottom_ghost, arr, top_ghost):
        lft = np.concatenate([bottom_ghost[None, :], arr], axis=0)
        rgt = np.concatenate([arr, top_ghost[None, :]], axis=0)
        return lft, rgt

    hL, hR = cat_x(gw[0], h, ge[0])
    uL, uR = cat_x(gw[1], u, ge[1])
    vL, vR = cat_x(gw[2], v, ge[2])
    zL, zR = cat_x(gw[3], z, ge[3])
    fx = rusanov_hydrostatic_flux(hL, uL, vL, zL, hR, uR, vR, zR, g)

    hB, hT = cat_y(gs[0], h, gn[0])
    uB, uT = cat_y(gs[1], u, gn[1])
    vB, vT = cat_y(gs[2], v, gn[2])
    zB, zT = cat_y(gs[3], z, gn[3])
    fy = rusanov_hydrostatic_flux(hB, vB, uB, zB, hT, vT, uT, zT, g)

    return FaceFluxes(fx[0], fx[1], fx[2], fx[3], fy[0], fy[1], fy[2], fy[3])


def flux_divergence_update(h, hu, hv, fl: FaceFluxes, dt: float, dx: float, dy: float):
    """Forward-Euler conservative update from face fluxes. Returns new (h, hu, hv)."""
    rx = dt / dx
    ry = dt / dy
    h_new = h - rx * (fl.fx_h[:, 1:] - fl.fx_h[:, :-1]) - ry * (fl.fy_h[1:, :] - fl.fy_h[:-1, :])
    hu_new = hu - rx * (fl.fx_n_left[:, 1:] - fl.fx_n_right[:, :-1]) - ry * (fl.fy_t[1:, :] - fl.fy_t[:-1, :])
    hv_new = hv - rx * (fl.fx_t[:, 1:] - fl.fx_t[:, :-1]) - ry * (fl.fy_n_left[1:, :] - fl.fy_n_right[:-1, :])
    return h_new, hu_new, hv_new


def cfl_timestep(h, u, v, dx: float, dy: float, g: float, cfl: float, dt_max: float = 60.0) -> float:
    """Adaptive explicit timestep [s] from the CFL condition.

    dt = cfl / max(a_x/dx + a_y/dy) with a = |velocity| + sqrt(g h) (gravity-wave celerity).
    """
    if not 0 < cfl <= 0.5:
        raise ValueError("CFL coefficient must be in (0, 0.5] for this scheme")
    c = np.sqrt(g * np.maximum(h, 0.0))
    rate = (np.abs(u) + c) / dx + (np.abs(v) + c) / dy
    rmax = float(rate.max())
    if rmax <= 0:
        return dt_max
    return min(cfl / rmax, dt_max)


def boundary_mass_inflow(fl: FaceFluxes, dx: float, dy: float) -> float:
    """Net volume flow INTO the domain through its outer faces [m^3/s]."""
    west = fl.fx_h[:, 0].sum() * dy
    east = -fl.fx_h[:, -1].sum() * dy
    south = fl.fy_h[0, :].sum() * dx
    north = -fl.fy_h[-1, :].sum() * dx
    return float(west + east + south + north)
