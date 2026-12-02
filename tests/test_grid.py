"""Grid dimensions, coordinates, transformations, bathymetry building and interpolation."""

import numpy as np
import pytest

from coastmind.data.bathymetry import RasterBathymetry, read_esri_ascii, to_model_grid, write_esri_ascii
from coastmind.data.metadata import BathymetryMetadata, DatumRegistry
from coastmind.data.preprocessing import fill_missing_nearest, interpolate_points_to_grid
from coastmind.physics.bathymetry import build_hypothetical_port
from coastmind.physics.grid import Grid, local_m_to_lonlat, lonlat_to_local_m


def test_grid_dimensions(cfgs):
    g = Grid.from_config(cfgs["domain"])
    assert g.shape == (60, 60)
    assert g.cell_area == pytest.approx(2500.0)
    assert g.x_centers[0] == pytest.approx(25.0) and g.x_centers[-1] == pytest.approx(2975.0)
    X, Y = g.meshgrid()
    assert X.shape == g.shape and Y[1, 0] - Y[0, 0] == pytest.approx(g.dy)


def test_invalid_grid_rejected():
    with pytest.raises(ValueError):
        Grid(nx=2, ny=10, dx=1, dy=1)
    with pytest.raises(ValueError):
        Grid(nx=10, ny=10, dx=-1, dy=1)


def test_index_of_and_resolution():
    g = Grid(nx=10, ny=5, dx=2.0, dy=4.0)
    assert g.index_of(3.0, 5.0) == (1, 1)
    with pytest.raises(ValueError):
        g.index_of(-1.0, 0.0)
    g2 = g.with_resolution(20, 10)
    assert g2.length_x == pytest.approx(g.length_x) and g2.dx == pytest.approx(1.0)


def test_coordinate_transform_roundtrip():
    g = Grid(nx=10, ny=10, dx=5, dy=5, rotation_deg=30.0)
    x = np.array([0.0, 12.5, 40.0])
    y = np.array([0.0, 7.5, 3.0])
    xw, yw = g.local_to_world(x, y, (1000.0, 2000.0))
    xb, yb = g.world_to_local(xw, yw, (1000.0, 2000.0))
    np.testing.assert_allclose(xb, x, atol=1e-9)
    np.testing.assert_allclose(yb, y, atol=1e-9)
    # rotation preserves distances
    assert np.hypot(xw[1] - xw[0], yw[1] - yw[0]) == pytest.approx(np.hypot(12.5, 7.5))


def test_lonlat_roundtrip():
    x, y = lonlat_to_local_m(np.array([121.51]), np.array([31.23]), 121.5, 31.2)
    lon, lat = local_m_to_lonlat(x, y, 121.5, 31.2)
    assert lon[0] == pytest.approx(121.51) and lat[0] == pytest.approx(31.23)
    assert 3000 < y[0] < 3500  # 0.03 deg latitude ~ 3.3 km


def test_port_layout(cfgs):
    g = Grid.from_config(cfgs["domain"])
    b = build_hypothetical_port(g, cfgs["domain"])
    assert b.z_b.shape == g.shape
    nav = b.navigation
    assert nav.sum() > 100
    assert not np.any(nav & b.solid)
    assert np.all(b.z_b[b.masks["basin"]] == pytest.approx(-12.0))
    assert b.masks["breakwater"].sum() > 0 and np.all(b.solid[b.masks["breakwater"]])
    assert b.masks["exclusion"].sum() > 0
    # offshore deeper than nearshore
    assert b.z_b[0, 5] < b.z_b[40, 5]


def test_port_layout_other_resolutions(cfgs):
    for n in (90, 120):
        g = Grid.from_config(cfgs["domain"]).with_resolution(n)
        b = build_hypothetical_port(g, cfgs["domain"])
        assert b.masks["breakwater"].sum() > 0 and b.navigation.sum() > 0


def test_fill_missing_and_interpolation():
    a = np.array([[1.0, np.nan], [3.0, 4.0]])
    f = fill_missing_nearest(a)
    assert np.all(np.isfinite(f))
    # linear plane is reproduced exactly by linear interpolation
    rng = np.random.default_rng(0)
    xp, yp = rng.uniform(0, 100, 400), rng.uniform(0, 100, 400)
    zp = -5 - 0.05 * xp + 0.02 * yp
    xg = np.linspace(20, 80, 7)
    yg = np.linspace(20, 80, 5)
    z, filled = interpolate_points_to_grid(xp, yp, zp, xg, yg)
    X, Y = np.meshgrid(xg, yg)
    np.testing.assert_allclose(z, -5 - 0.05 * X + 0.02 * Y, atol=1e-6)
    assert not filled.any()


def test_ascii_roundtrip_and_datum_check(tmp_path):
    x = np.arange(5) * 10.0 + 5
    y = np.arange(4) * 10.0 + 5
    z = -10 + 0.1 * np.add.outer(y, x)
    z[1, 2] = np.nan
    path = tmp_path / "b.asc"
    write_esri_ascii(path, RasterBathymetry(x, y, z))
    r = read_esri_ascii(path)
    np.testing.assert_allclose(r.z[np.isfinite(z)], z[np.isfinite(z)], atol=1e-3)
    assert np.isnan(r.z[1, 2])

    g = Grid(nx=4, ny=3, dx=10, dy=10, x0=5, y0=5)
    reg = DatumRegistry()
    meta = BathymetryMetadata("t", "unit test", "synthetic", "LOCAL", "LAT")
    with pytest.raises(ValueError):
        to_model_grid(r, meta, g, reg)          # LAT -> MODEL_MSL undocumented: must fail
    reg.register("LAT", "MODEL_MSL", -1.0, "unit-test assumption")
    zb, _ = to_model_grid(r, meta, g, reg)
    assert zb.shape == g.shape and np.all(np.isfinite(zb))
