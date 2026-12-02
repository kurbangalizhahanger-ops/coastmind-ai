"""Hydrodynamic verification: equilibrium, constant flow, CFL, positivity, dam break."""

import numpy as np
import pytest

from coastmind.physics.boundaries import BoundarySet, SideBoundary, TimeSeries
from coastmind.physics.grid import Grid
from coastmind.physics.hydrodynamics import cfl_timestep, rusanov_hydrostatic_flux
from coastmind.physics.solver import HydrodynamicSolver, SolverSettings
from coastmind.physics.state import HydroState, NumericalInstabilityError, still_water_state
from coastmind.physics.wave_model import compute_wave_field, solve_wavenumber
from coastmind.physics.wind import drag_coefficient_wu1982, wind_stress

G = 9.81


def _solver(grid, z, bcs=None, solid=None, **kw):
    solid = np.zeros(grid.shape, bool) if solid is None else solid
    return HydrodynamicSolver(grid, z, solid, bcs or BoundarySet.closed(), SolverSettings(**kw))


def test_still_water_flat_bed(small_grid):
    z = np.full(small_grid.shape, -5.0)
    s = _solver(small_grid, z)
    s.initialize(still_water_state(z, 0.0))
    s.run(120.0)
    assert np.abs(s.state.hu).max() < 1e-12 and np.abs(s.state.hv).max() < 1e-12
    np.testing.assert_allclose(s.state.h, 5.0, atol=1e-12)


def test_lake_at_rest_irregular_bed_with_dry_island(small_grid, rng):
    """Well-balanced property: eta = const must stay exactly at rest, even with dry cells."""
    X, Y = small_grid.meshgrid()
    z = -3.0 + 4.0 * np.exp(-((X - 100) ** 2 + (Y - 80) ** 2) / 900.0) + 0.2 * rng.standard_normal(small_grid.shape)
    assert (z > 0).any()  # island is dry
    s = _solver(small_grid, z)
    s.initialize(still_water_state(z, 0.0))
    s.run(300.0)
    u, v = s.state.velocities(1e-3)
    assert np.abs(u).max() < 1e-10 and np.abs(v).max() < 1e-10
    eta = s.state.h + z
    wet = s.state.h > 0
    np.testing.assert_allclose(eta[wet], 0.0, atol=1e-10)


def test_constant_uniform_flow_preserved():
    """Frictionless uniform flow over a flat bed with inflow/outflow boundaries stays uniform."""
    g = Grid(nx=30, ny=5, dx=10, dy=10)
    z = np.full(g.shape, -4.0)
    bcs = BoundarySet(west=SideBoundary("inflow_velocity", velocity=lambda t: (0.5, 0.0)),
                      east=SideBoundary("transmissive"), south=SideBoundary("wall"), north=SideBoundary("wall"))
    s = _solver(g, z, bcs, manning_n=0.0)
    st = still_water_state(z, 0.0)
    st.hu[:] = 4.0 * 0.5
    s.initialize(st)
    s.run(200.0)
    u, v = s.state.velocities(1e-3)
    np.testing.assert_allclose(u, 0.5, atol=1e-10)
    np.testing.assert_allclose(s.state.h, 4.0, atol=1e-10)


def test_cfl_timestep_formula():
    h = np.full((3, 3), 4.0)
    u = np.full((3, 3), 1.0)
    v = np.zeros((3, 3))
    dt = cfl_timestep(h, u, v, 10.0, 10.0, G, 0.45)
    c = np.sqrt(G * 4.0)
    assert dt == pytest.approx(0.45 / ((1 + c) / 10 + c / 10))
    with pytest.raises(ValueError):
        cfl_timestep(h, u, v, 10.0, 10.0, G, 0.9)


def test_flux_consistency():
    """Rusanov flux equals the physical flux when left and right states are identical."""
    h, un, ut, z = (np.array([2.0]), np.array([0.7]), np.array([-0.3]), np.array([-1.0]))
    fh, fnl, fnr, ft = rusanov_hydrostatic_flux(h, un, ut, z, h, un, ut, z, G)
    assert fh[0] == pytest.approx(2.0 * 0.7)
    assert fnl[0] == pytest.approx(2.0 * 0.7 ** 2 + 0.5 * G * 4.0)
    assert ft[0] == pytest.approx(2.0 * 0.7 * -0.3)


def _ritter(x, t, h0, x0):
    """Analytical dam break on a dry frictionless bed (Ritter, 1892)."""
    c0 = np.sqrt(G * h0)
    xi = (x - x0) / t
    h = np.where(xi <= -c0, h0, np.where(xi >= 2 * c0, 0.0, (2 * c0 - xi) ** 2 / (9 * G)))
    return h


def _dam_break_error(nx, t_end=10.0, h0=1.0, length=200.0):
    g = Grid(nx=nx, ny=3, dx=length / nx, dy=length / nx)
    z = np.zeros(g.shape)
    X, _ = g.meshgrid()
    st = HydroState(h=np.where(X < length / 2, h0, 0.0), hu=np.zeros(g.shape), hv=np.zeros(g.shape))
    s = _solver(g, z, manning_n=0.0, h_dry=1e-6, cfl=0.45)
    s.initialize(st)
    s.run(t_end)
    exact = _ritter(g.x_centers, t_end, h0, length / 2)
    num = s.state.h[1]
    assert np.all(num >= 0)
    return float(np.mean(np.abs(num - exact))), s


def test_dam_break_ritter_and_positivity():
    err, s = _dam_break_error(200)
    assert err < 0.02          # L1 error [m] for h0 = 1 m
    assert abs(s.mass_balance_error()) < 1e-8


def test_grid_refinement_converges():
    errs = [_dam_break_error(n)[0] for n in (50, 100, 200)]
    assert errs[0] > errs[1] > errs[2]
    order = np.log2(errs[1] / errs[2])
    assert order > 0.5          # first-order scheme with a front: expect ~0.6-1


def test_instability_detected():
    st = HydroState(h=np.full((3, 3), np.nan), hu=np.zeros((3, 3)), hv=np.zeros((3, 3)))
    with pytest.raises(NumericalInstabilityError):
        st.validate(1e-3, 10.0)


def test_wind_drag_and_setup_direction():
    assert drag_coefficient_wu1982(10.0) == pytest.approx(1.45e-3)
    tx, ty = wind_stress(10.0, 0.0, 1.225)
    assert tx == pytest.approx(1.225 * 1.45e-3 * 100) and abs(ty) < 1e-12
    # closed basin + eastward wind -> water piles up at the east end (wind setup)
    g = Grid(nx=40, ny=3, dx=50, dy=50)
    z = np.full(g.shape, -3.0)
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings(),
                           wind=lambda t: (tx / 1025.0, 0.0))
    s.initialize(still_water_state(z, 0.0))
    s.run(3600.0)
    eta = s.state.h[1] + z[1]
    assert eta[-1] > eta[0]
    assert abs(s.mass_balance_error()) < 1e-6


def test_wave_dispersion_and_field():
    k = solve_wavenumber(8.0, np.array([1.0, 10.0, 200.0]))
    omega = 2 * np.pi / 8.0
    np.testing.assert_allclose(G * k * np.tanh(k * np.array([1.0, 10.0, 200.0])), omega ** 2, rtol=1e-8)
    assert k[2] == pytest.approx(omega ** 2 / G, rel=1e-6)   # deep water limit
    depth = np.array([[0.5, 2.0, 10.0]])
    wf = compute_wave_field(depth, 1.5, 8.0, 90.0, gamma=0.6, shelter_mask=None, shelter_coef=1.0)
    assert np.all(wf.hs <= 0.6 * depth + 1e-12)
    assert np.all(wf.u_orbital >= 0)


def test_time_series_forcing():
    ts = TimeSeries([[0, 1.0], [10, 3.0]])
    assert ts(5) == pytest.approx(2.0) and ts(-5) == 1.0 and ts(50) == 3.0
    with pytest.raises(ValueError):
        TimeSeries([[0, 1.0], [0, 2.0]])
