"""Numerical VERIFICATION suite (does the code solve its equations correctly?).

This is not validation against nature: no real observations are involved.
Writes results/tables/verification.csv and results/figures/fig00_dam_break_verification.png.

Tests:
  V1 lake at rest on irregular bed with a dry island (well-balancing)
  V2 closed-basin water-mass conservation with wetting/drying
  V3 dam break on a dry bed vs Ritter analytical solution + grid refinement order
  V4 steady wind set-up in a closed basin vs analytical slope  d(eta)/dx = tau / (rho g h)
  V5 steady uniform flow on a sloping channel vs Manning normal depth
  V6 closed-domain sediment conservation of the Exner scheme
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from coastmind.config import PROJECT_ROOT
from coastmind.physics.boundaries import BoundarySet, SideBoundary
from coastmind.physics.grid import Grid
from coastmind.physics.solver import HydrodynamicSolver, SolverSettings
from coastmind.physics.state import HydroState, still_water_state
from coastmind.physics.wind import wind_stress
from coastmind.sediment.exner import exner_bed_change, upwind_face_fluxes
from coastmind.visualization.figures import fig_dam_break

G = 9.81
rows = []


def record(test, quantity, value, criterion, passed, note=""):
    rows.append({"test": test, "quantity": quantity, "value": value, "criterion": criterion,
                 "result": "PASS" if passed else "FAIL", "note": note})


def v1():
    g = Grid(nx=40, ny=30, dx=20, dy=20)
    X, Y = g.meshgrid()
    z = -3 + 4 * np.exp(-((X - 400) ** 2 + (Y - 300) ** 2) / 20000) + 0.1 * np.sin(X / 37) * np.cos(Y / 23)
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings())
    s.initialize(still_water_state(z, 0.0))
    s.run(1800)
    u, v = s.state.velocities(1e-3)
    vmax = float(np.hypot(u, v).max())
    record("V1 lake at rest", "max |U| after 1800 s [m/s]", vmax, "< 1e-10", vmax < 1e-10)


def v2():
    g = Grid(nx=40, ny=30, dx=20, dy=20)
    X, Y = g.meshgrid()
    z = -2 + 2.5 * np.exp(-((X - 400) ** 2 + (Y - 300) ** 2) / 15000)
    st = still_water_state(z, 0.0)
    st.h = np.where(X < 200, st.h + 0.8, st.h)
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings())
    s.initialize(st)
    v0 = st.total_volume(g.cell_area)
    s.run(1800)
    rel = abs(s.state.total_volume(g.cell_area) - v0) / v0
    record("V2 closed-basin mass", "relative volume change [-]", rel, "< 1e-12", rel < 1e-12,
           f"min depth {s.state.h.min():.2e} m (must be >= 0)")


def dam_break(nx, t_end=10.0, h0=1.0, L=200.0):
    g = Grid(nx=nx, ny=3, dx=L / nx, dy=L / nx)
    X, _ = g.meshgrid()
    st = HydroState(np.where(X < L / 2, h0, 0.0), np.zeros(g.shape), np.zeros(g.shape))
    s = HydrodynamicSolver(g, np.zeros(g.shape), np.zeros(g.shape, bool), BoundarySet.closed(),
                           SolverSettings(manning_n=0.0, h_dry=1e-6))
    s.initialize(st)
    s.run(t_end)
    c0 = np.sqrt(G * h0)
    xi = (g.x_centers - L / 2) / t_end
    exact = np.where(xi <= -c0, h0, np.where(xi >= 2 * c0, 0.0, (2 * c0 - xi) ** 2 / (9 * G)))
    return g.x_centers, s.state.h[1], exact, float(np.mean(np.abs(s.state.h[1] - exact)))


def v3():
    ns = [50, 100, 200, 400]
    res = [dam_break(n) for n in ns]
    errs = [r[3] for r in res]
    order = float(np.log2(errs[-2] / errs[-1]))
    for n, e in zip(ns, errs):
        record("V3 dam break (Ritter)", f"L1 depth error, {n} cells [m]", e, "decreasing with refinement", True)
    record("V3 dam break (Ritter)", "observed order (200->400 cells)", order, "> 0.5 (first-order scheme)",
           order > 0.5 and all(np.diff(errs) < 0))
    xf = np.linspace(0, 200, 2000)
    c0 = np.sqrt(G)
    xi = (xf - 100) / 10
    exact = np.where(xi <= -c0, 1.0, np.where(xi >= 2 * c0, 0.0, (2 * c0 - xi) ** 2 / (9 * G)))
    fig_dam_break(xf, [res[0][1], res[2][1]], exact, ["50 cells", "200 cells"], [res[0][0], res[2][0]], errs, ns,
                  PROJECT_ROOT / "results" / "figures" / "fig00_dam_break_verification.png")


def v4():
    g = Grid(nx=60, ny=3, dx=100, dy=100)
    h0 = 5.0
    z = np.full(g.shape, -h0)
    tx, _ = wind_stress(15.0, 0.0, 1.225)
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings(manning_n=0.03),
                           wind=lambda t: (tx / 1025.0, 0.0))
    s.initialize(still_water_state(z, 0.0))
    s.run(6 * 3600)
    # the impulsive start excites a seiche (period 2L/sqrt(gh) ~ 1700 s) that quadratic friction damps
    # only slowly, so the steady set-up is measured as the time-average over the next 4 h (> 8 periods)
    acc = {"eta": np.zeros(g.nx), "t": 0.0}

    def cb(solver, dt):
        acc["eta"] += dt * (solver.state.h[1] + z[1])
        acc["t"] += dt

    s.run(10 * 3600, callback=cb)
    eta = acc["eta"] / acc["t"]
    slope_num = float(np.polyfit(g.x_centers[5:-5], eta[5:-5], 1)[0])
    slope_ana = tx / (1025.0 * G * h0)
    rel = abs(slope_num - slope_ana) / slope_ana
    record("V4 wind set-up", "surface slope numerical / analytical [-]", slope_num / slope_ana, "within 5 %",
           rel < 0.05, f"analytical slope {slope_ana:.3e}")


def v5():
    n, S, U = 0.025, 5e-4, 0.8
    hn = (U * n / np.sqrt(S)) ** 1.5
    g = Grid(nx=200, ny=3, dx=25, dy=25)
    z = -S * g.meshgrid()[0]
    bcs = BoundarySet(west=SideBoundary("inflow_velocity", velocity=lambda t: (U, 0.0)),
                      east=SideBoundary("transmissive"))
    st = HydroState(np.full(g.shape, hn), np.full(g.shape, hn * U), np.zeros(g.shape))
    s = HydrodynamicSolver(g, z, np.zeros(g.shape, bool), bcs, SolverSettings(manning_n=n))
    s.initialize(st)
    s.run(4 * 3600)
    mid = s.state.h[1, 60:140]
    rel = float(abs(mid.mean() - hn) / hn)
    record("V5 uniform flow (Manning)", "mid-channel depth / normal depth [-]", float(mid.mean() / hn), "within 5 %",
           rel < 0.05, f"normal depth {hn:.3f} m")


def v6():
    rng = np.random.default_rng(0)
    shape = (30, 30)
    qx, qy = rng.normal(0, 1e-4, shape), rng.normal(0, 1e-4, shape)
    z = rng.normal(-5, 1, shape)
    inactive = rng.random(shape) < 0.1
    total = 0.0
    for _ in range(100):
        ff = upwind_face_fluxes(qx, qy, inactive, {}, z_b=z, slope_coef=1.6, dx=10, dy=10)
        dz = exner_bed_change(ff, 10, 10, 50.0, 0.4, inactive)
        z = z + dz
        total += dz.sum()
    record("V6 Exner closed domain", "sum of bed change after 100 steps [m]", float(abs(total)), "< 1e-9",
           abs(total) < 1e-9)


def main():
    for f in (v1, v2, v3, v4, v5, v6):
        f()
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results" / "tables" / "verification.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
