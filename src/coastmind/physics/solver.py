"""Hydrodynamic time integration: initialisation, one step, run loop, checks.

One step (duration dt from the CFL condition):
    1. desingularised velocities u, v from (h, hu, hv)
    2. ghost cells from the boundary conditions at time t
    3. Rusanov + hydrostatic-reconstruction fluxes, conservative update
    4. explicit wind-stress source (wet cells only)
    5. point-implicit Manning friction
    6. dry/solid cleanup, positivity check, mass-budget bookkeeping

Solid cells (land, breakwaters) are represented by a high numerical bed
(``wall_elevation_m``) so that the hydrostatic reconstruction makes them act as
reflective walls; their depth is kept at zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .boundaries import BoundarySet
from .friction import manning_implicit_factor
from .grid import Grid
from .hydrodynamics import (FaceFluxes, boundary_mass_inflow, cfl_timestep, compute_face_fluxes,
                            flux_divergence_update)
from .state import HydroState, NumericalInstabilityError

WindFunc = Callable[[float], tuple[float, float]]   # t -> (Fx, Fy) kinematic stress [m^2/s^2]


@dataclass
class SolverSettings:
    g: float = 9.81
    cfl: float = 0.45
    h_dry: float = 1e-3
    wall_elevation: float = 20.0
    max_velocity: float = 10.0
    manning_n: float = 0.022
    wind_min_depth: float = 0.05
    dt_max: float = 60.0

    @classmethod
    def from_config(cls, physics_cfg: dict, manning_n: float | None = None) -> "SolverSettings":
        c = physics_cfg["constants"]
        nm = physics_cfg["numerics"]
        return cls(g=float(c["g"]), cfl=float(nm["cfl"]), h_dry=float(nm["h_dry"]),
                   wall_elevation=float(nm["wall_elevation_m"]), max_velocity=float(nm["max_velocity"]),
                   manning_n=float(physics_cfg["friction"]["manning_n"] if manning_n is None else manning_n),
                   wind_min_depth=float(physics_cfg["wind"].get("min_depth_m", 0.05)))


@dataclass
class MassBudget:
    """Water-volume bookkeeping [m^3]."""

    initial_volume: float
    boundary_inflow: float = 0.0
    clipped_volume: float = 0.0   # volume added by clipping tiny negative depths to zero

    def error(self, current_volume: float) -> float:
        """Absolute mass-balance error [m^3]: V(t) - V(0) - inflow - clipping."""
        return current_volume - self.initial_volume - self.boundary_inflow - self.clipped_volume


@dataclass
class HydrodynamicSolver:
    grid: Grid
    z_b: np.ndarray                     # physical bed elevation [m]
    solid: np.ndarray                   # bool mask of no-flow cells
    boundaries: BoundarySet
    settings: SolverSettings = field(default_factory=SolverSettings)
    wind: WindFunc | None = None
    state: HydroState | None = None
    last_fluxes: FaceFluxes | None = None
    budget: MassBudget | None = None
    n_steps: int = 0

    def __post_init__(self) -> None:
        if self.z_b.shape != self.grid.shape or self.solid.shape != self.grid.shape:
            raise ValueError("Bed and solid mask must match grid shape")
        self.z_b = self.z_b.astype(float).copy()

    # ------------------------------------------------------------------ setup
    @property
    def z_numerical(self) -> np.ndarray:
        """Bed used by the flux scheme: solid cells raised to the wall elevation."""
        return np.where(self.solid, np.maximum(self.z_b, self.settings.wall_elevation), self.z_b)

    def initialize(self, state: HydroState) -> None:
        if state.h.shape != self.grid.shape:
            raise ValueError("Initial state has wrong shape")
        st = state.copy()
        st.h = np.where(self.solid, 0.0, np.maximum(st.h, 0.0))
        st.hu = np.where(self.solid, 0.0, st.hu)
        st.hv = np.where(self.solid, 0.0, st.hv)
        st.validate(self.settings.h_dry, self.settings.max_velocity)
        self.state = st
        self.budget = MassBudget(initial_volume=st.total_volume(self.grid.cell_area))
        self.n_steps = 0

    def set_bed(self, z_b: np.ndarray) -> None:
        """Replace the bed (used by morphodynamic coupling). Water depth h is kept,
        so water volume is conserved and eta = h + z_b is recomputed."""
        if z_b.shape != self.grid.shape:
            raise ValueError("Bed shape mismatch")
        self.z_b = z_b

    # ------------------------------------------------------------------ stepping
    def compute_dt(self) -> float:
        s = self._require_state()
        u, v = s.velocities(self.settings.h_dry)
        return cfl_timestep(s.h, u, v, self.grid.dx, self.grid.dy, self.settings.g,
                            self.settings.cfl, self.settings.dt_max)

    def step(self, dt: float | None = None) -> float:
        """Advance one explicit step; returns the dt used [s]."""
        s = self._require_state()
        st = self.settings
        if dt is None:
            dt = self.compute_dt()
        if not dt > 0:
            raise NumericalInstabilityError(f"Non-positive timestep {dt}")
        u, v = s.velocities(st.h_dry)
        fl = compute_face_fluxes(s.h, u, v, self.z_numerical, self.boundaries, s.t, st.g, st.h_dry)
        h, hu, hv = flux_divergence_update(s.h, s.hu, s.hv, fl, dt, self.grid.dx, self.grid.dy)

        # positivity: clip round-off negatives and record the volume this adds
        neg = h < 0.0
        clipped = 0.0
        if np.any(neg):
            clipped = float(-h[neg].sum() * self.grid.cell_area)
            h[neg] = 0.0
        dry = h <= st.h_dry
        hu[dry] = 0.0
        hv[dry] = 0.0

        if self.wind is not None:
            fx, fy = self.wind(s.t)
            if fx or fy:
                wet = h > st.wind_min_depth
                hu = np.where(wet, hu + dt * fx, hu)
                hv = np.where(wet, hv + dt * fy, hv)

        safe_h = np.where(dry, 1.0, h)
        un = np.where(dry, 0.0, hu / safe_h)
        vn = np.where(dry, 0.0, hv / safe_h)
        fac = manning_implicit_factor(h, un, vn, st.manning_n, dt, st.g, st.h_dry)
        hu = hu / fac
        hv = hv / fac

        h[self.solid] = 0.0
        hu[self.solid] = 0.0
        hv[self.solid] = 0.0

        self.budget.boundary_inflow += dt * boundary_mass_inflow(fl, self.grid.dx, self.grid.dy)
        self.budget.clipped_volume += clipped
        s.h, s.hu, s.hv = h, hu, hv
        s.t += dt
        self.last_fluxes = fl
        self.n_steps += 1
        return dt

    def run(self, t_end: float, callback: Callable[["HydrodynamicSolver", float], None] | None = None,
            validate_every: int = 50, max_steps: int = 2_000_000) -> None:
        """Integrate until ``t_end`` [s]; the last step is shortened to land exactly on it."""
        s = self._require_state()
        while s.t < t_end - 1e-9:
            dt = min(self.compute_dt(), t_end - s.t)
            self.step(dt)
            if callback is not None:
                callback(self, dt)
            if self.n_steps % validate_every == 0:
                s.validate(self.settings.h_dry, self.settings.max_velocity)
            if self.n_steps > max_steps:
                raise NumericalInstabilityError("Maximum number of steps exceeded")
        s.validate(self.settings.h_dry, self.settings.max_velocity)

    def mass_balance_error(self) -> float:
        """Current absolute water-volume balance error [m^3]."""
        s = self._require_state()
        return self.budget.error(s.total_volume(self.grid.cell_area))

    def _require_state(self) -> HydroState:
        if self.state is None:
            raise RuntimeError("Solver not initialised - call initialize() first")
        return self.state
