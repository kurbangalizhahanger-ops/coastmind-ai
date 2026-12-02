"""Boundary-condition behaviour."""

import numpy as np
import pytest

from coastmind.physics.boundaries import (BoundarySet, SideBoundary, build_scenario_boundaries, ghost_state,
                                          ramp, TimeSeries)
from coastmind.physics.grid import Grid
from coastmind.physics.solver import HydrodynamicSolver, SolverSettings
from coastmind.physics.state import still_water_state


def test_wall_ghost_reflects_normal_velocity():
    h = np.array([2.0, 3.0])
    u = np.array([0.5, -0.2])
    v = np.array([0.1, 0.3])
    z = np.array([-2.0, -3.0])
    hg, ug, vg, zg = ghost_state("west", SideBoundary("wall"), 0.0, h, u, v, z, 1e-3)
    np.testing.assert_allclose(ug, -u)
    np.testing.assert_allclose(vg, v)
    hg, ug, vg, zg = ghost_state("north", SideBoundary("wall"), 0.0, h, u, v, z, 1e-3)
    np.testing.assert_allclose(vg, -v)


def test_closed_walls_no_mass_flux():
    g = Grid(nx=12, ny=10, dx=20, dy=20)
    z = np.full(g.shape, -3.0)
    X, Y = g.meshgrid()
    st = still_water_state(z, 0.0)
    st.h += 0.3 * np.exp(-((X - 120) ** 2 + (Y - 100) ** 2) / 2000)   # initial hump
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings())
    s.initialize(st)
    v0 = s.state.total_volume(g.cell_area)
    s.run(600.0)
    assert s.budget.boundary_inflow == 0.0
    assert s.state.total_volume(g.cell_area) == pytest.approx(v0, rel=1e-13)


def test_water_level_boundary_drives_level():
    g = Grid(nx=6, ny=20, dx=50, dy=50)
    z = np.full(g.shape, -5.0)
    # ramped level: an instantaneous step would excite a long-lived seiche (period ~4L/sqrt(gh))
    bcs = BoundarySet(south=SideBoundary("water_level", level=lambda t: 0.5 * ramp(t, 1800.0)))
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), bcs, SolverSettings(manning_n=0.03))
    s.initialize(still_water_state(z, 0.0))
    s.run(7200.0)
    eta = s.state.h + z
    assert np.allclose(eta, 0.5, atol=0.02)          # basin fills to the boundary level
    assert abs(s.mass_balance_error()) < 1e-6        # inflow fully accounted for


def test_inflow_depth_scaling():
    h = np.array([1.0, 10.0, 20.0])
    bc = SideBoundary("inflow_velocity", velocity=lambda t: (0.6, 0.0), reference_depth=10.0)
    _, ug, _, _ = ghost_state("west", bc, 0.0, h, np.zeros(3), np.zeros(3), -h, 1e-3)
    np.testing.assert_allclose(ug, 0.6 * (h / 10.0) ** (2 / 3))


def test_scenario_boundaries_choose_upstream_side(cfgs):
    east = build_scenario_boundaries(cfgs["physics"], 0.5, 0.0, TimeSeries(0.4), 10.0)
    west = build_scenario_boundaries(cfgs["physics"], 0.5, 0.0, TimeSeries(0.4), 170.0)
    assert east.west.kind == "inflow_velocity" and east.east.kind == "transmissive"
    assert west.east.kind == "inflow_velocity" and west.west.kind == "transmissive"
    assert east.south.kind == "water_level" and east.north.kind == "wall"
    assert east.south.level(0.0) == 0.0                     # ramp starts at zero
    assert ramp(0.0, 100) == 0.0 and ramp(100.0, 100) == 1.0


def test_invalid_boundary_kind():
    with pytest.raises(ValueError):
        SideBoundary("periodic")
    with pytest.raises(ValueError):
        SideBoundary("water_level")
