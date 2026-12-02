"""Mass conservation of water and sediment (closed and open domains), and the coupled model."""

import numpy as np
import pytest

from coastmind.experiments.runner import run_scenario
from coastmind.experiments.scenarios import named_scenarios
from coastmind.physics.boundaries import BoundarySet
from coastmind.physics.grid import Grid
from coastmind.physics.solver import HydrodynamicSolver, SolverSettings
from coastmind.physics.state import still_water_state
from coastmind.sediment.exner import exner_bed_change, upwind_face_fluxes


def test_closed_domain_water_mass(rng):
    g = Grid(nx=25, ny=20, dx=20, dy=20)
    X, Y = g.meshgrid()
    z = -4 + 3.5 * np.exp(-((X - 250) ** 2 + (Y - 200) ** 2) / 8000)
    st = still_water_state(z, 0.0)
    st.h = np.where(X < 150, st.h + 0.5, st.h)   # step in surface -> sloshing incl. wetting/drying
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings())
    s.initialize(st)
    v0 = s.state.total_volume(g.cell_area)
    s.run(900.0)
    assert np.all(s.state.h >= 0)
    rel = abs(s.state.total_volume(g.cell_area) - v0) / v0
    assert rel < 1e-12
    assert s.budget.clipped_volume < 1e-9 * v0


def test_closed_domain_sediment_mass(rng):
    shape = (12, 15)
    qx = rng.normal(0, 1e-4, shape)
    qy = rng.normal(0, 1e-4, shape)
    z = rng.normal(-5, 0.5, shape)
    inactive = np.zeros(shape, bool)
    inactive[4:6, 7:9] = True
    ff = upwind_face_fluxes(qx, qy, inactive, {}, z_b=z, slope_coef=1.6, dx=10, dy=10)
    dz = exner_bed_change(ff, 10, 10, 500.0, 0.4, inactive)
    assert abs(dz.sum()) < 1e-12 * np.abs(dz).sum() + 1e-15
    assert np.all(dz[inactive] == 0)


@pytest.mark.slow
def test_coupled_run_budgets_small(cfgs):
    """End-to-end coupled run on a coarse grid: water and sediment budgets close."""
    sc = named_scenarios(cfgs["scenarios"])["S3"]
    ds = run_scenario(sc, None, cfgs, nx=30, duration_s=5400.0, output_interval_s=900.0, spinup_s=1800.0)
    vol = float(ds.water_volume[-1])
    assert abs(float(ds.water_mass_error[-1])) < 1e-9 * vol
    dz = (ds.z_b[-1] - ds.z_b_initial).values
    bed_change = float(dz.sum()) * float(ds.attrs["grid_dx_m"]) * float(ds.attrs["grid_dy_m"])
    scale = max(abs(bed_change), 1.0)
    assert abs(float(ds.sediment_mass_error[-1])) < 1e-6 * scale + 1e-6
    assert np.all(ds.h.values >= 0)
    assert np.isfinite(ds.z_b.values).all()
    assert np.abs(dz).max() > 0      # morphology actually ran
