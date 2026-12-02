"""Sequential hydrodynamic-morphodynamic coupling and output recording.

Each hydrodynamic step (after a hydro-only spin-up):
    1. solve water flow (HydrodynamicSolver.step)
    2. update the parametric wave field (every ``wave_update_s`` seconds)
    3. compute bed shear stresses and sediment transport
    4. update the bed with the Exner equation using dt_morph = MORFAC * dt
    5. pass the new bed to the solver: depth h is kept (water volume conserved),
       free surface eta = h + z_b is recomputed
    6. continue

Safeguards: non-negative depth and finite values (HydroState.validate), a maximum bed
change per step, water and sediment mass budgets recorded at every snapshot.

MORFAC (Roelvink 2006) multiplies bed changes so that T_hydro of flow represents
MORFAC * T_hydro of morphological time. It assumes the flow adapts quickly to the bed
and that forcing is statistically steady over the multiplied period - it is NOT valid
for resolving individual storms in detail; results with large MORFAC are approximate.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

from . import __version__
from .physics.bathymetry import PortBathymetry
from .physics.boundaries import TimeSeries, build_scenario_boundaries, ramp
from .physics.grid import Grid
from .physics.solver import HydrodynamicSolver, SolverSettings
from .physics.state import still_water_state
from .physics.wave_model import WaveField, compute_wave_field
from .physics.wind import wind_momentum_source
from .sediment.erosion import equilibrium_concentration
from .sediment.exner import (SedimentBudget, boundary_sediment_inflow, exner_bed_change,
                             upwind_face_fluxes)
from .sediment.properties import SedimentProperties
from .sediment.suspended_load import SuspendedSedimentModel
from .sediment.transport import TransportField, compute_transport


class MorphologicalInstabilityError(RuntimeError):
    """Raised when the bed changes faster than the configured safety limit."""


@dataclass
class Forcing:
    """Environmental forcing of one scenario (each entry may vary in time)."""

    tidal_amplitude: float = 0.6                 # [m]
    mean_level: TimeSeries = field(default_factory=lambda: TimeSeries(0.0))        # [m]
    current_speed: TimeSeries = field(default_factory=lambda: TimeSeries(0.5))     # [m/s]
    current_direction_deg: float = 0.0           # toward, CCW from +x [deg]
    wind_speed: TimeSeries = field(default_factory=lambda: TimeSeries(0.0))        # [m/s]
    wind_direction_deg: float = 90.0             # [deg]
    wave_height: TimeSeries = field(default_factory=lambda: TimeSeries(0.0))       # Hs [m]
    wave_period: TimeSeries = field(default_factory=lambda: TimeSeries(8.0))       # Tp [s]
    wave_direction_deg: float = 90.0             # [deg]

    @classmethod
    def from_scenario(cls, sc: dict[str, Any]) -> "Forcing":
        return cls(tidal_amplitude=float(sc["tidal_amplitude_m"]),
                   mean_level=TimeSeries(sc.get("mean_level_m", 0.0)),
                   current_speed=TimeSeries(sc["current_speed_ms"]),
                   current_direction_deg=float(sc["current_direction_deg"]),
                   wind_speed=TimeSeries(sc["wind_speed_ms"]),
                   wind_direction_deg=float(sc["wind_direction_deg"]),
                   wave_height=TimeSeries(sc["wave_height_m"]),
                   wave_period=TimeSeries(sc["wave_period_s"]),
                   wave_direction_deg=float(sc["wave_direction_deg"]))


@dataclass
class ModelOptions:
    manning_n: float = 0.022
    d50: float = 2.0e-4
    theta_cr_factor: float = 1.0
    formula: str = "soulsby_van_rijn"
    morfac: float = 20.0
    morphology: bool = True
    suspended: bool = False
    cfl: float | None = None
    spinup_s: float = 3600.0
    duration_s: float = 25200.0
    output_interval_s: float = 1800.0
    wave_update_s: float = 300.0


class MorphodynamicModel:
    """Coupled flow-waves-sediment-bed model for one scenario."""

    def __init__(self, grid: Grid, bathy: PortBathymetry, physics_cfg: dict, sediment_cfg: dict,
                 forcing: Forcing, options: ModelOptions, scenario_id: str = "scenario",
                 scenario_meta: dict | None = None):
        self.grid = grid
        self.bathy = bathy
        self.physics_cfg = physics_cfg
        self.sediment_cfg = sediment_cfg
        self.forcing = forcing
        self.opt = options
        self.scenario_id = scenario_id
        self.scenario_meta = scenario_meta or {}

        settings = SolverSettings.from_config(physics_cfg, manning_n=options.manning_n)
        if options.cfl is not None:
            settings.cfl = float(options.cfl)
        bcs = build_scenario_boundaries(physics_cfg, forcing.tidal_amplitude, forcing.mean_level,
                                        forcing.current_speed, forcing.current_direction_deg)
        self.t_ramp = float(physics_cfg["boundaries"].get("ramp_duration_s", 0.0))
        self.solver = HydrodynamicSolver(grid, bathy.z_b.copy(), bathy.solid, bcs, settings,
                                         wind=self._wind if physics_cfg["wind"].get("enabled", True) else None)
        self.solver.initialize(still_water_state(bathy.z_b, 0.0, bathy.solid))
        self.sed = SedimentProperties.from_config(sediment_cfg, physics_cfg, d50=options.d50,
                                                  theta_cr_factor=options.theta_cr_factor)
        tcfg = sediment_cfg["transport"]
        self.min_sed_depth = float(tcfg.get("min_depth_m", 0.1))
        self.slope_coef = float(tcfg.get("bed_slope_coefficient", 1.6))
        self.svr_z0 = float(tcfg.get("svr_z0_m", 0.006))
        self.max_dz_step = float(sediment_cfg["morphology"].get("max_bed_change_per_step_m", 0.05))
        self.open_sides = {side: bcs.side(side).kind != "wall" for side in ("west", "east", "south", "north")}
        self.sed_budget = SedimentBudget(porosity=self.sed.porosity)
        self.suspended = (SuspendedSedimentModel(grid.shape, self.sed.settling_velocity,
                                                 float(sediment_cfg["suspended"].get("near_bed_concentration_factor", 1.0)))
                          if options.suspended else None)
        self.wcfg = physics_cfg["waves"]
        self.waves: WaveField | None = None
        self._last_wave_update = -np.inf
        self.transport: TransportField | None = None
        self.z_initial = bathy.z_b.copy()
        self.diagnostics: dict[str, Any] = {"dt_min": np.inf, "dt_max": 0.0, "max_dz_step": 0.0}

    # ----------------------------------------------------------------- forcing
    def _wind(self, t: float) -> tuple[float, float]:
        c = self.physics_cfg["constants"]
        w = ramp(t, self.t_ramp) * self.forcing.wind_speed(t)
        return wind_momentum_source(w, self.forcing.wind_direction_deg, float(c["rho_air"]), float(c["rho_water"]))

    def _update_waves(self, t: float, force: bool = False) -> None:
        if not self.wcfg.get("enabled", True):
            self.waves = None
            return
        if not force and t - self._last_wave_update < self.opt.wave_update_s:
            return
        hs0 = ramp(t, self.t_ramp) * self.forcing.wave_height(t)
        self.waves = compute_wave_field(
            self.solver.state.h, hs0, self.forcing.wave_period(t), self.forcing.wave_direction_deg,
            gamma=float(self.wcfg["breaking_index_gamma"]), shelter_mask=self.bathy.masks["basin"],
            shelter_coef=float(self.wcfg["harbour_sheltering_coefficient"]),
            g=self.solver.settings.g, apply_shoaling=bool(self.wcfg.get("apply_shoaling", True)),
            smoothing_length_m=float(self.wcfg.get("depth_smoothing_length_m", 0.0)),
            dx=self.grid.dx, dy=self.grid.dy)
        self._last_wave_update = t

    def _compute_transport(self) -> TransportField:
        s = self.solver.state
        u, v = s.velocities(self.solver.settings.h_dry)
        formula = self.opt.formula
        return compute_transport(s.h, u, v, self.solver.z_b, self.waves, self.sed, self.grid.dx, self.grid.dy,
                                 formula=formula, rho=float(self.physics_cfg["constants"]["rho_water"]),
                                 min_depth=self.min_sed_depth, svr_z0=self.svr_z0, solid=self.bathy.solid)

    # ----------------------------------------------------------------- coupling
    def _morph_step(self, dt: float, h_before: np.ndarray) -> None:
        tr = self._compute_transport()
        self.transport = tr
        dt_m = self.opt.morfac * dt
        qx, qy = tr.qx, tr.qy
        exchange = None
        if self.suspended is not None and tr.q_suspended_eq is not None:
            # bed-load part only in Exner; suspended part handled by the advection model
            mag = tr.magnitude
            safe = np.where(mag > 0, mag, 1.0)
            frac_bed = np.where(mag > 0, np.clip((mag - tr.q_suspended_eq) / safe, 0.0, 1.0), 0.0)
            qx, qy = qx * frac_bed, qy * frac_bed
            s = self.solver.state
            u, v = s.velocities(self.solver.settings.h_dry)
            c_eq = equilibrium_concentration(tr.q_suspended_eq, s.h, np.hypot(u, v), self.min_sed_depth)
            before = self.suspended.total_suspended_volume(self.grid.cell_area)
            exchange, inflow = self.suspended.step(h_before, s.h, self.solver.last_fluxes, c_eq, dt,
                                                   self.grid.dx, self.grid.dy, self.bathy.solid,
                                                   self.solver.settings.h_dry)
            after = self.suspended.total_suspended_volume(self.grid.cell_area)
            # MORFAC scales the bed exchange; the suspended pool itself evolves in hydro time
            self.sed_budget.suspended_change_solid += (after - before) * self.opt.morfac
            self.sed_budget.boundary_inflow_solid += inflow * self.opt.morfac
        inactive = ~tr.active if tr.active is not None else self.bathy.solid
        ff = upwind_face_fluxes(qx, qy, inactive, self.open_sides, z_b=self.solver.z_b,
                                slope_coef=self.slope_coef, dx=self.grid.dx, dy=self.grid.dy)
        dz = exner_bed_change(ff, self.grid.dx, self.grid.dy, dt_m, self.sed.porosity, self.bathy.solid)
        if exchange is not None:
            dz = dz + self.opt.morfac * exchange / (1.0 - self.sed.porosity)
            dz[self.bathy.solid] = 0.0
        step_max = float(np.abs(dz).max())
        self.diagnostics["max_dz_step"] = max(self.diagnostics["max_dz_step"], step_max)
        if step_max > self.max_dz_step:
            raise MorphologicalInstabilityError(
                f"Bed change {step_max:.3f} m in one step exceeds limit {self.max_dz_step} m "
                f"(t={self.solver.state.t:.0f} s). Reduce MORFAC or the CFL number.")
        self.sed_budget.boundary_inflow_solid += dt_m * boundary_sediment_inflow(ff, self.grid.dx, self.grid.dy)
        self.sed_budget.bed_volume_change += float(dz.sum() * self.grid.cell_area)
        self.solver.set_bed(self.solver.z_b + dz)

    # ----------------------------------------------------------------- running
    def run(self, verbose: bool = False) -> xr.Dataset:
        """Run spin-up + morphodynamic period and return the snapshot dataset."""
        o = self.opt
        snapshots: list[dict[str, Any]] = []
        out_times = list(np.arange(o.spinup_s, o.duration_s + 1e-6, o.output_interval_s))
        t_wall = _time.perf_counter()
        solver = self.solver
        next_idx = 0
        while next_idx < len(out_times):
            target = out_times[next_idx]
            while solver.state.t < target - 1e-9:
                dt = min(solver.compute_dt(), target - solver.state.t)
                h_before = solver.state.h.copy() if self.suspended is not None else solver.state.h
                solver.step(dt)
                self.diagnostics["dt_min"] = min(self.diagnostics["dt_min"], dt)
                self.diagnostics["dt_max"] = max(self.diagnostics["dt_max"], dt)
                self._update_waves(solver.state.t)
                if o.morphology and solver.state.t > o.spinup_s + 1e-9:
                    self._morph_step(dt, h_before)
                if solver.n_steps % 50 == 0:
                    solver.state.validate(solver.settings.h_dry, solver.settings.max_velocity)
            solver.state.validate(solver.settings.h_dry, solver.settings.max_velocity)
            self._update_waves(solver.state.t, force=True)
            self.transport = self._compute_transport()
            snapshots.append(self._snapshot())
            if verbose:
                s = snapshots[-1]
                print(f"[{self.scenario_id}] t={s['t']/3600:.2f} h  max|U|={s['max_speed']:.2f} m/s  "
                      f"mass err={s['water_mass_error']:.2e} m3  sed err={s['sediment_mass_error']:.2e} m3")
            next_idx += 1
        self.diagnostics["wall_time_s"] = _time.perf_counter() - t_wall
        self.diagnostics["n_steps"] = solver.n_steps
        return self._to_dataset(snapshots)

    def _snapshot(self) -> dict[str, Any]:
        s = self.solver.state
        u, v = s.velocities(self.solver.settings.h_dry)
        tr = self.transport
        w = self.waves
        zeros = np.zeros(self.grid.shape)
        t = s.t
        return {
            "t": t,
            "eta": np.where(self.bathy.solid, np.nan, s.h + self.solver.z_b),
            "h": s.h.copy(), "u": u, "v": v, "z_b": self.solver.z_b.copy(),
            "tau_max": tr.tau_max, "tau_c": tr.tau_c, "tau_w": tr.tau_w, "theta_max": tr.theta_max,
            "qx": tr.qx, "qy": tr.qy, "mobile": tr.mobile.astype(np.int8),
            "hs_local": w.hs if w is not None else zeros, "u_orbital": w.u_orbital if w is not None else zeros,
            "c_susp": (self.suspended.concentration(s.h, self.solver.settings.h_dry)
                       if self.suspended is not None else zeros),
            "max_speed": float(np.hypot(u, v).max()),
            "water_volume": s.total_volume(self.grid.cell_area),
            "water_mass_error": self.solver.mass_balance_error(),
            "sediment_mass_error": self.sed_budget.error(),
            "sediment_boundary_inflow": self.sed_budget.boundary_inflow_solid,
            "bc_level": self.solver.boundaries.south.level(t) if self.solver.boundaries.south.level else 0.0,
            "f_current_speed": ramp(t, self.t_ramp) * self.forcing.current_speed(t),
            "f_wind_speed": ramp(t, self.t_ramp) * self.forcing.wind_speed(t),
            "f_wave_height": ramp(t, self.t_ramp) * self.forcing.wave_height(t),
            "f_wave_period": self.forcing.wave_period(t),
        }

    def _to_dataset(self, snaps: list[dict[str, Any]]) -> xr.Dataset:
        g = self.grid
        times = np.array([s["t"] for s in snaps])
        fields = {
            "eta": ("m", "free-surface elevation relative to MODEL_MSL"),
            "h": ("m", "water depth"), "u": ("m/s", "depth-averaged velocity, x"),
            "v": ("m/s", "depth-averaged velocity, y"), "z_b": ("m", "bed elevation relative to MODEL_MSL"),
            "tau_max": ("Pa", "maximum combined wave-current skin bed shear stress"),
            "tau_c": ("Pa", "current skin bed shear stress"), "tau_w": ("Pa", "wave skin bed shear stress amplitude"),
            "theta_max": ("1", "Shields parameter from tau_max"),
            "qx": ("m2/s", "volumetric sediment transport per unit width, x"),
            "qy": ("m2/s", "volumetric sediment transport per unit width, y"),
            "mobile": ("1", "1 where threshold of motion is exceeded"),
            "hs_local": ("m", "local significant wave height (parametric)"),
            "u_orbital": ("m/s", "near-bed orbital velocity amplitude"),
            "c_susp": ("1", "depth-averaged volumetric suspended concentration (0 if disabled)"),
        }
        data_vars = {}
        for name, (units, desc) in fields.items():
            arr = np.stack([s[name] for s in snaps]).astype(np.float32 if name != "mobile" else np.int8)
            data_vars[name] = (("time", "y", "x"), arr, {"units": units, "long_name": desc})
        scalars = {
            "max_speed": "m/s", "water_volume": "m3", "water_mass_error": "m3", "sediment_mass_error": "m3",
            "sediment_boundary_inflow": "m3", "bc_level": "m", "f_current_speed": "m/s", "f_wind_speed": "m/s",
            "f_wave_height": "m", "f_wave_period": "s",
        }
        for name, units in scalars.items():
            data_vars[name] = (("time",), np.array([s[name] for s in snaps], dtype=float), {"units": units})
        data_vars["z_b_initial"] = (("y", "x"), self.z_initial.astype(np.float32), {"units": "m"})
        for mname, mask in self.bathy.masks.items():
            data_vars[f"mask_{mname}"] = (("y", "x"), mask.astype(np.int8), {})
        if self.bathy.environmental_weight is not None:
            data_vars["environmental_weight"] = (("y", "x"), self.bathy.environmental_weight.astype(np.float32),
                                                 {"units": "1"})
        morph_time = np.maximum(times - self.opt.spinup_s, 0.0) * (self.opt.morfac if self.opt.morphology else 0.0)
        ds = xr.Dataset(
            data_vars,
            coords={"time": ("time", times, {"units": "s", "long_name": "hydrodynamic time since start"}),
                    "morph_time": ("time", morph_time, {"units": "s", "long_name": "morphological time (MORFAC x)"}),
                    "x": ("x", g.x_centers, {"units": "m"}), "y": ("y", g.y_centers, {"units": "m"})},
        )
        attrs = {
            "title": "CoastMind AI synthetic simulation output",
            "data_nature": "SYNTHETIC - numerical model output for a hypothetical port, not observations",
            "coastmind_version": __version__, "scenario_id": self.scenario_id,
            "grid_dx_m": g.dx, "grid_dy_m": g.dy, "grid_nx": g.nx, "grid_ny": g.ny,
            "horizontal_crs": self.physics_cfg.get("_crs", "LOCAL:CoastMind-hypothetical"),
            "vertical_datum": "MODEL_MSL",
            "manning_n": self.opt.manning_n, "d50_m": self.opt.d50, "d90_m": self.sed.d90,
            "porosity": self.sed.porosity, "rho_s": self.sed.rho_s, "theta_cr": self.sed.theta_cr,
            "theta_cr_factor": self.opt.theta_cr_factor, "settling_velocity_ms": self.sed.settling_velocity,
            "transport_formula": self.opt.formula, "morfac": self.opt.morfac, "spinup_s": self.opt.spinup_s,
            "cfl": self.solver.settings.cfl, "suspended_enabled": int(self.opt.suspended),
            "tidal_amplitude_m": self.forcing.tidal_amplitude,
            "current_direction_deg": self.forcing.current_direction_deg,
            "wind_direction_deg": self.forcing.wind_direction_deg,
            "wave_direction_deg": self.forcing.wave_direction_deg,
            "n_steps": int(self.solver.n_steps), "dt_min_s": float(self.diagnostics["dt_min"]),
            "dt_max_s": float(self.diagnostics["dt_max"]), "max_dz_step_m": float(self.diagnostics["max_dz_step"]),
            "wall_time_s": float(self.diagnostics.get("wall_time_s", np.nan)),
        }
        for k, v in self.scenario_meta.items():
            if isinstance(v, (int, float, str)):
                attrs[f"scenario_{k}"] = v
        ds.attrs.update(attrs)
        return ds
