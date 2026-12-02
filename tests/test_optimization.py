"""Navigation depth, dredging volumes, constraints and the LP planner."""

import numpy as np
import pytest

from coastmind.optimization.constraints import (DredgingConstraints, charted_depth, depth_deficit, dredge_volume,
                                                instantaneous_depth)
from coastmind.optimization.cost_model import CostModel
from coastmind.optimization.dredging import evaluate_plan, lp_plan, priority_map, threshold_plan
from coastmind.optimization.scheduler import build_schedule

A = 2500.0


def _cons(**kw):
    base = dict(required_depth=10.5, chart_datum_below_msl=1.0, max_excavation=1.5, capacity_m3=1e9, budget=1e12,
                advance_maintenance=0.5)
    base.update(kw)
    return DredgingConstraints(**base)


def test_depth_definitions():
    z = np.array([-12.0, -11.0, -10.0])
    np.testing.assert_allclose(charted_depth(z, 1.0), [11.0, 10.0, 9.0])
    np.testing.assert_allclose(instantaneous_depth(np.array([0.5, 0.5, 0.5]), z), [12.5, 11.5, 10.5])
    nav = np.array([True, True, False])
    np.testing.assert_allclose(depth_deficit(z, 10.5, 1.0, nav), [0.0, 0.5, 0.0])


def test_volume_formula():
    deficit = np.array([[0.0, 0.5], [1.0, 0.2]])
    assert dredge_volume(deficit, A) == pytest.approx(A * 1.7)
    with pytest.raises(ValueError):
        dredge_volume(deficit, -1.0)


def test_lp_meets_requirement_when_unconstrained():
    z = np.array([[-12.0, -11.2, -10.8, -10.2]])   # charted depths 11.0, 10.2, 9.8, 9.2 m
    nav = np.ones_like(z, bool)
    cost = CostModel()
    cons = _cons()
    res = lp_plan(z, cons, nav, np.zeros_like(z), np.ones_like(z), A, cost)
    np.testing.assert_allclose(res.cut, [[0.0, 0.3, 0.7, 1.3]], atol=1e-7)   # exactly the deficit
    ev = evaluate_plan(res.cut, z, cons, nav, np.zeros_like(z), A, cost)
    assert ev["compliance_fraction"] == pytest.approx(1.0)
    assert ev["remaining_shortfall_volume_m3"] == pytest.approx(0.0, abs=1e-6)
    assert all(cons.check_plan(res.cut, nav, A, cost.unit_cost, cost.mobilisation).values())


def test_lp_respects_exclusion_capacity_and_max_cut():
    z = np.array([[-9.0, -9.0, -9.0, -9.0]])     # deficit 2.5 m everywhere
    nav = np.ones_like(z, bool)
    excl = np.array([[True, False, False, False]])
    cost = CostModel()
    cons = _cons(capacity_m3=2 * A, exclusion_mask=excl)
    pr = np.array([[1.0, 1.0, 0.5, 0.5]])
    res = lp_plan(z, cons, nav, np.zeros_like(z), pr, A, cost)
    assert res.cut[0, 0] == 0.0                              # exclusion zone untouched
    assert np.all(res.cut <= 1.5 + 1e-9)                     # max excavation
    assert res.cut.sum() * A <= 2 * A + 1e-6                 # capacity
    assert res.cut[0, 1] == pytest.approx(1.5)               # highest priority first
    checks = cons.check_plan(res.cut, nav, A, cost.unit_cost, cost.mobilisation)
    assert all(checks.values()), checks


def test_threshold_plan_and_capacity():
    z = np.array([[-11.0, -10.9, -12.5]])          # charted depths 10.0, 9.9, 11.5
    nav = np.ones_like(z, bool)
    cost = CostModel()
    cut = threshold_plan(z, _cons(), nav, trigger_margin=0.3, cell_area=A, cost=cost)
    np.testing.assert_allclose(cut, [[1.0, 1.1, 0.0]])       # to d_req + advance = 11.0 m
    small = threshold_plan(z, _cons(capacity_m3=A), nav, 0.3, A, cost)
    assert small.sum() * A == pytest.approx(A)               # truncated to capacity, deepest deficit first
    assert small[0, 1] == pytest.approx(1.0) or small[0, 1] == pytest.approx(1.1)


def test_priority_and_schedule():
    nav = np.array([[True, True, True, False]])
    masks = {"navigation": nav, "basin": np.array([[True, False, False, False]]),
             "channel": np.array([[False, True, False, False]]), "entrance": np.array([[False, False, True, False]])}
    p = priority_map(masks)
    np.testing.assert_allclose(p, [[0.7, 0.9, 1.0, 0.0]])
    cut = np.array([[0.5, 0.5, 0.5, 0.0]])
    sch = build_schedule(cut, p, np.arange(4) * 50.0, np.array([0.0]), A, daily_production_m3=A)
    assert list(sch["priority"]) == [1.0, 0.9, 0.7]
    assert sch["volume_m3"].sum() == pytest.approx(1.5 * A)
    assert sch["day"].max() == 2


def test_cost_model():
    c = CostModel(unit_cost=10, mobilisation=100)
    assert c.dredging_cost(0) == 0.0
    assert c.dredging_cost(10) == pytest.approx(200.0)
    assert c.dredging_cost(10, reactive=True) == pytest.approx(10 * 15 + 100)
    with pytest.raises(ValueError):
        CostModel(reactive_multiplier=0.5)
