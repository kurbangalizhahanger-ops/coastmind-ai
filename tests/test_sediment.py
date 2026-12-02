"""Sediment properties, shear stress, transport formulas and Exner updates."""

import numpy as np
import pytest

from coastmind.sediment.erosion import classify_bed_change, equilibrium_concentration, pickup_rate
from coastmind.sediment.deposition import deposited_volume, deposition_rate, eroded_volume
from coastmind.sediment.exner import exner_bed_change, flux_divergence, upwind_face_fluxes
from coastmind.sediment.properties import SedimentProperties
from coastmind.sediment.shear_stress import combined_shear_stress, current_shear_stress, wave_shear_stress
from coastmind.sediment.transport import compute_transport, mpm_wong_parker, soulsby_van_rijn

SED = SedimentProperties(d50=2e-4, d90=4e-4)


def test_sediment_properties_reasonable():
    assert 4 < SED.d_star < 6                       # 0.2 mm sand
    assert 0.03 < SED.theta_cr < 0.08               # Shields curve for fine sand
    assert 0.01 < SED.settling_velocity < 0.04      # ~2-3 cm/s for 0.2 mm sand
    assert SED.tau_cr == pytest.approx(SED.theta_cr * 9.81 * (2650 - 1025) * 2e-4)
    with pytest.raises(ValueError):
        SedimentProperties(d50=-1.0)
    with pytest.raises(ValueError):
        SedimentProperties(porosity=1.2)


def test_shear_stress_behaviour():
    tc = current_shear_stress(np.array([5.0]), np.array([1.0]), SED.z0_grain, 1025.0)
    assert 0.5 < tc[0] < 3.0
    tw = wave_shear_stress(np.array([0.5]), 8.0, SED.z0_grain, 1025.0)
    tm, tmax = combined_shear_stress(tc, tw, np.array([np.pi / 2]))
    assert tm[0] >= tc[0] and tmax[0] >= tm[0]
    tm0, tmax0 = combined_shear_stress(tc, np.zeros(1), np.zeros(1))
    assert tm0[0] == pytest.approx(tc[0]) and tmax0[0] == pytest.approx(tc[0])


def test_transport_threshold_and_monotonic():
    h = np.full(5, 5.0)
    U = np.array([0.0, 0.1, 0.5, 1.0, 1.5])
    q = soulsby_van_rijn(h, U, np.zeros(5), SED)
    assert q[0] == 0.0 and q[1] == 0.0               # below threshold -> no transport
    assert np.all(np.diff(q[2:]) > 0)                # increases with velocity
    assert 1e-6 < q[3] < 1e-3                        # order of magnitude for 1 m/s over 0.2 mm sand
    # waves increase transport when a current is present
    assert soulsby_van_rijn(h[3:4], U[3:4], np.array([0.5]), SED)[0] > q[3]
    qb = mpm_wong_parker(np.array([0.01, 0.0495, 0.2]), SED)
    assert qb[0] == 0 and qb[1] == 0 and qb[2] > 0


def test_sediment_free_bed_stability():
    """Still water -> zero transport -> no bed change."""
    shape = (8, 10)
    h = np.full(shape, 5.0)
    z = -h
    tr = compute_transport(h, np.zeros(shape), np.zeros(shape), z, None, SED, 10, 10)
    ff = upwind_face_fluxes(tr.qx, tr.qy, ~tr.active, {"west": True, "east": True}, z_b=z, slope_coef=1.6,
                            dx=10, dy=10)
    dz = exner_bed_change(ff, 10, 10, 1000.0, SED.porosity, np.zeros(shape, bool))
    assert np.all(dz == 0.0)


def test_uniform_flux_gives_no_bed_change():
    """Spatially uniform transport has zero divergence: the bed must not change."""
    shape = (6, 8)
    qx = np.full(shape, 1e-4)
    qy = np.zeros(shape)
    ff = upwind_face_fluxes(qx, qy, np.zeros(shape, bool), {"west": True, "east": True})
    np.testing.assert_allclose(flux_divergence(ff, 10, 10), 0.0, atol=1e-18)


def test_exner_deposition_where_transport_decreases():
    shape = (1, 5)
    qx = np.array([[4e-4, 3e-4, 2e-4, 1e-4, 1e-4]])
    ff = upwind_face_fluxes(qx, np.zeros(shape), np.zeros(shape, bool), {"west": True, "east": True})
    dz = exner_bed_change(ff, 10.0, 10.0, 100.0, 0.4, np.zeros(shape, bool))
    # cells 1-3 receive more than they export -> deposition; analytic value for cell 1:
    assert dz[0, 1] == pytest.approx(100.0 / 0.6 * (4e-4 - 3e-4) / 10.0)
    assert np.all(dz[0, 1:4] > 0) and dz[0, 0] == 0.0 and dz[0, 4] == 0.0


def test_solid_and_dry_faces_blocked():
    shape = (3, 3)
    qx = np.full(shape, 1e-4)
    inactive = np.zeros(shape, bool)
    inactive[1, 1] = True
    ff = upwind_face_fluxes(qx, np.zeros(shape), inactive, {})
    assert ff.qx_face[1, 1] == 0.0 and ff.qx_face[1, 2] == 0.0


def test_slope_term_moves_sediment_downslope():
    shape = (1, 4)
    q0 = np.full(shape, 1e-4)
    z = np.array([[-1.0, -2.0, -3.0, -4.0]])   # bed slopes down to +x
    flat = upwind_face_fluxes(q0, np.zeros(shape), np.zeros(shape, bool), {}, z_b=np.zeros(shape),
                              slope_coef=1.6, dx=10, dy=10)
    slope = upwind_face_fluxes(q0, np.zeros(shape), np.zeros(shape, bool), {}, z_b=z, slope_coef=1.6, dx=10, dy=10)
    assert np.all(slope.qx_face[0, 1:-1] > flat.qx_face[0, 1:-1])   # downslope flow transports more


def test_erosion_deposition_helpers():
    c_eq = equilibrium_concentration(np.array([1e-4]), np.array([5.0]), np.array([1.0]))
    assert c_eq[0] == pytest.approx(2e-5)
    assert pickup_rate(c_eq, 0.02)[0] == pytest.approx(0.02 * 2e-5)
    assert deposition_rate(np.array([1e-4]), 0.02)[0] == pytest.approx(2e-6)
    dz = np.array([[0.2, -0.1, 0.005]])
    assert list(classify_bed_change(dz)[0]) == [1, -1, 0]
    assert deposited_volume(dz, 100.0) == pytest.approx(20.5)
    assert eroded_volume(dz, 100.0) == pytest.approx(10.0)
