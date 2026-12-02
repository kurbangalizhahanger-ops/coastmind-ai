"""Dredging strategies and their evaluation.

Strategies compared (all on the same scenario, same constraints, same cost model):

1. No predictive maintenance ("reactive"): nothing is dredged at t0. At the end of the
   horizon every shortfall must be fixed by unplanned dredging at a higher unit cost.
2. Threshold-based: at t0 dredge every navigation cell whose CURRENT charted depth is
   within ``trigger_margin`` of the requirement, down to d_req + advance maintenance.
3. AI-assisted (linear programme): use the PREDICTED bed at t0 + horizon and solve
        min  sum_i A [(c_unit + lambda p_env w_i) x_i + P_i s_i]
        s.t. x_i + s_i >= deficit_i              (navigation depth, softened by slack s_i)
             sum_i A x_i <= capacity              (dredger capacity)
             c_unit sum_i A x_i <= budget - mobilisation
             0 <= x_i <= max_excavation,  x_i = 0 in exclusion zones
   where deficit_i = max(0, d_req + safety - d_CD,pred,i) and P_i = shortfall penalty x
   priority. Solved with scipy.optimize.linprog (HiGHS).
4. Oracle (perfect foresight): the same LP using the TRUE simulated future bed. This is
   an upper bound on what any predictor could achieve, not a deployable strategy.

Evaluation applies each plan's cut at t0 to the TRUE simulated future bed
(z_true(t_end) - cut) and reports compliance and costs. Limitation: the feedback of the
dredged trench on flow and infill is not re-simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

from .constraints import DredgingConstraints, charted_depth, depth_deficit, dredge_volume
from .cost_model import CostModel


def priority_map(masks: dict[str, np.ndarray]) -> np.ndarray:
    """Navigational priority weight per cell [-]: entrance 1.0, channel 0.9, basin 0.7."""
    p = np.zeros(masks["navigation"].shape)
    p[masks["basin"]] = 0.7
    p[masks["channel"]] = 0.9
    p[masks["entrance"]] = 1.0
    return np.where(masks["navigation"], p, 0.0)


def _enforce_capacity(cut: np.ndarray, order_key: np.ndarray, cell_area: float, cons: DredgingConstraints,
                      cost: CostModel) -> np.ndarray:
    """Greedy truncation: keep cells in descending ``order_key`` until capacity/budget is used."""
    cut = cut.copy()
    vol_cap = min(cons.capacity_m3, max(cons.budget - cost.mobilisation, 0.0) / cost.unit_cost)
    idx = np.argsort(-order_key, axis=None)
    used = 0.0
    flat = cut.ravel()
    for k in idx:
        v = flat[k] * cell_area
        if v <= 0:
            continue
        if used + v <= vol_cap:
            used += v
        else:
            frac = max(vol_cap - used, 0.0) / v
            flat[k] *= frac
            used = vol_cap
    return flat.reshape(cut.shape)


def threshold_plan(z_now: np.ndarray, cons: DredgingConstraints, nav: np.ndarray, trigger_margin: float,
                   cell_area: float, cost: CostModel) -> np.ndarray:
    """Cut depth [m] per cell for the threshold strategy."""
    d = charted_depth(z_now, cons.chart_datum_below_msl)
    allowed = cons.allowed(nav)
    trigger = allowed & (d < cons.required_depth + trigger_margin)
    target = cons.required_depth + cons.advance_maintenance
    cut = np.where(trigger, np.clip(target - d, 0.0, cons.max_excavation), 0.0)
    return _enforce_capacity(cut, cons.required_depth - d, cell_area, cons, cost)


@dataclass
class LPResult:
    cut: np.ndarray
    status: str
    objective: float
    residual_deficit: np.ndarray


def lp_plan(z_forecast: np.ndarray, cons: DredgingConstraints, nav: np.ndarray, env_weight: np.ndarray,
            priority: np.ndarray, cell_area: float, cost: CostModel, safety_margin: np.ndarray | float = 0.0
            ) -> LPResult:
    """Optimal cut [m] per cell from the linear programme described in the module docstring."""
    shape = z_forecast.shape
    d = charted_depth(np.nan_to_num(z_forecast, nan=0.0), cons.chart_datum_below_msl)
    margin = np.broadcast_to(np.asarray(safety_margin, dtype=float), shape)
    deficit = np.where(nav, np.maximum(0.0, cons.required_depth + margin - d), 0.0)
    need = np.nonzero(deficit.ravel() > 1e-9)[0]
    cut = np.zeros(shape)
    if need.size == 0:
        return LPResult(cut, "nothing to dredge", 0.0, deficit)
    allowed = cons.allowed(nav).ravel()[need]
    n = need.size
    A = cell_area
    w = env_weight.ravel()[need]
    pr = np.maximum(priority.ravel()[need], 0.1)
    c = np.concatenate([A * (cost.unit_cost + cost.env_lambda * cost.env_unit_penalty * w),
                        A * cost.shortfall_penalty * pr])
    # x_i + s_i >= deficit_i  ->  -x_i - s_i <= -deficit_i
    A_ub = np.zeros((n + 2, 2 * n))
    A_ub[np.arange(n), np.arange(n)] = -1.0
    A_ub[np.arange(n), n + np.arange(n)] = -1.0
    b_ub = list(-deficit.ravel()[need])
    A_ub[n, :n] = A
    A_ub[n + 1, :n] = A * cost.unit_cost
    b_ub += [cons.capacity_m3, max(cons.budget - cost.mobilisation, 0.0)]
    bounds = [(0.0, cons.max_excavation if ok else 0.0) for ok in allowed] + [(0.0, None)] * n
    res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub), bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Dredging LP failed: {res.message}")
    flat = cut.ravel()
    flat[need] = np.clip(res.x[:n], 0.0, cons.max_excavation)
    resid = np.zeros(shape).ravel()
    resid[need] = res.x[n:]
    return LPResult(flat.reshape(shape), res.message, float(res.fun), resid.reshape(shape))


def evaluate_plan(cut: np.ndarray, z_true_future: np.ndarray, cons: DredgingConstraints, nav: np.ndarray,
                  env_weight: np.ndarray, cell_area: float, cost: CostModel) -> dict[str, Any]:
    """Apply ``cut`` to the true future bed and measure compliance, volumes and costs."""
    z_after = np.where(nav, z_true_future - cut, z_true_future)
    deficit = depth_deficit(z_after, cons.required_depth, cons.chart_datum_below_msl, nav)
    planned_vol = float(cut.sum() * cell_area)
    shortfall_vol = dredge_volume(deficit, cell_area)
    compliant = (deficit <= 1e-6) & nav
    planned_cost = cost.dredging_cost(planned_vol)
    reactive_cost = cost.dredging_cost(shortfall_vol, reactive=True)
    env_cost = cost.environmental_cost(cut, env_weight, cell_area)
    return {
        "planned_volume_m3": planned_vol,
        "remaining_shortfall_volume_m3": shortfall_vol,
        "compliance_fraction": float(compliant.sum() / max(nav.sum(), 1)),
        "n_noncompliant_cells": int((nav & ~compliant).sum()),
        "min_charted_depth_m": float(charted_depth(z_after, cons.chart_datum_below_msl)[nav].min()),
        "planned_cost_hcu": planned_cost,
        "environmental_cost_hcu": env_cost,
        "reactive_cost_hcu": reactive_cost,
        "total_cost_hcu": planned_cost + cost.env_lambda * env_cost + reactive_cost,
        "post_dredge_charted_depth": charted_depth(z_after, cons.chart_datum_below_msl),
    }
