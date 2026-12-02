"""Publication-style Matplotlib figures. Visualisation only - no physics here.

Every function saves one PNG and returns (path, caption). Captions state what is shown,
units, the scenario and that data are SYNTHETIC model output.
Colour conventions: bed change uses the diverging 'BrBG' map (brown = erosion,
blue-green = deposition) with limits symmetric about zero; depths use 'viridis'.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

DPI = 200
SOLID_COLOR = "#5b5b5b"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 100})


def _km(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    return ds["x"].values / 1000.0, ds["y"].values / 1000.0


def _map(ax, ds, arr, cmap, label, vmin=None, vmax=None, solid=True):
    x, y = _km(ds)
    a = np.array(arr, dtype=float)
    s = ds["mask_solid"].values.astype(bool)
    if solid:
        a = np.where(s, np.nan, a)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(SOLID_COLOR)
    im = ax.pcolormesh(x, y, a, cmap=cm, vmin=vmin, vmax=vmax, shading="nearest")
    cb = plt.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label(label)
    nav = ds["mask_navigation"].values
    ax.contour(x, y, nav, levels=[0.5], colors="white", linewidths=0.6, linestyles="--")
    ax.set_xlabel("x (alongshore) [km]")
    ax.set_ylabel("y (cross-shore) [km]")
    ax.set_aspect("equal")
    return im


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _sym(a: np.ndarray, q: float = 99.5) -> float:
    v = np.nanpercentile(np.abs(a), q) if np.isfinite(a).any() else 1.0
    return float(max(v, 1e-6))


SYN = "Synthetic model output, hypothetical port."


def fig_bathymetry(ds, out: Path, which: str = "initial"):
    z = ds["z_b_initial"].values if which == "initial" else ds["z_b"].values[-1]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    _map(ax, ds, z, "viridis", "bed elevation z_b [m, MODEL_MSL]", vmin=-16, vmax=0)
    t = "Initial" if which == "initial" else f"Final ({ds['morph_time'].values[-1] / 86400:.1f} morph. days)"
    ax.set_title(f"{t} bathymetry - {ds.attrs['scenario_id']}")
    cap = (f"{t} bed elevation z_b (m relative to the model mean sea level, positive up) for scenario "
           f"{ds.attrs['scenario_id']}. Grey: land and breakwaters (no flow). Dashed white line: navigation area "
           f"(approach channel, entrance, basin). {SYN}")
    return _save(fig, out), cap


def fig_scalar_field(ds, out: Path, field: str, k: int, cmap: str, label: str, title: str, cap: str,
                     vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    _map(ax, ds, ds[field].values[k], cmap, label, vmin, vmax)
    ax.set_title(f"{title} - {ds.attrs['scenario_id']}, t = {ds['time'].values[k] / 3600:.1f} h")
    return _save(fig, out), cap + f" Snapshot at hydrodynamic time {ds['time'].values[k] / 3600:.1f} h. {SYN}"


def fig_velocity(ds, out: Path, k: int, vectors: bool = True):
    u, v = ds["u"].values[k], ds["v"].values[k]
    sp = np.hypot(u, v)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    _map(ax, ds, sp, "magma", "|U| [m/s]", 0, max(float(np.nanmax(sp)), 0.05))
    if vectors:
        x, y = _km(ds)
        st = max(1, len(x) // 20)
        X, Y = np.meshgrid(x, y)
        wet = ds["h"].values[k] > 0.1
        uu = np.where(wet, u, np.nan)
        vv = np.where(wet, v, np.nan)
        ax.quiver(X[::st, ::st], Y[::st, ::st], uu[::st, ::st], vv[::st, ::st], color="white", scale=12,
                  width=0.004)
    ax.set_title(f"Depth-averaged current - {ds.attrs['scenario_id']}, t = {ds['time'].values[k] / 3600:.1f} h")
    cap = (f"Depth-averaged current speed |U| (colour, m/s) with velocity vectors (every "
           f"{max(1, ds.sizes['x'] // 20)} cells) at t = {ds['time'].values[k] / 3600:.1f} h, scenario "
           f"{ds.attrs['scenario_id']}. {SYN}")
    return _save(fig, out), cap


def fig_transport(ds, out: Path, k: int):
    q = np.hypot(ds["qx"].values[k], ds["qy"].values[k])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    _map(ax, ds, np.log10(np.maximum(q, 1e-9)), "inferno", "log10 |q| [m^2/s]", -7, None)
    ax.set_title(f"Sediment transport rate - {ds.attrs['scenario_id']}")
    cap = (f"Magnitude of the volumetric sediment transport rate per unit width |q| (log10 scale, m^2/s, "
           f"Soulsby-van Rijn total load) at t = {ds['time'].values[k] / 3600:.1f} h, scenario "
           f"{ds.attrs['scenario_id']}. Values below 1e-7 m^2/s are effectively no transport. {SYN}")
    return _save(fig, out), cap


def fig_bed_change(ds, out: Path, kind: str = "difference", threshold: float = 0.01):
    dz = ds["z_b"].values[-1] - ds["z_b_initial"].values
    days = ds["morph_time"].values[-1] / 86400
    lim = _sym(dz)
    if kind == "erosion":
        arr, cmap, lab, vmin, vmax = np.where(dz < -threshold, -dz, np.nan), "Oranges", "erosion depth [m]", 0, lim
        title, what = "Erosion", f"Erosion depth (bed lowering > {threshold} m)"
    elif kind == "deposition":
        arr, cmap, lab, vmin, vmax = np.where(dz > threshold, dz, np.nan), "GnBu", "deposition thickness [m]", 0, lim
        title, what = "Deposition", f"Deposition thickness (bed rise > {threshold} m)"
    else:
        arr, cmap, lab, vmin, vmax = dz, "BrBG", "dz_b [m]", -lim, lim
        title, what = "Seabed elevation change", "Bed elevation change dz_b = z_b(end) - z_b(start)"
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    _map(ax, ds, arr, cmap, lab, vmin, vmax)
    ax.set_title(f"{title} after {days:.1f} morph. days - {ds.attrs['scenario_id']}")
    cap = (f"{what} in metres after {days:.1f} days of morphological time (MORFAC = "
           f"{ds.attrs['morfac']:.0f}), scenario {ds.attrs['scenario_id']}. Colour limits clipped at the 99.5th "
           f"percentile of |dz| ({lim:.2f} m). {SYN}")
    return _save(fig, out), cap


def fig_prediction_maps(ds, out: Path, truth: np.ndarray, pred: np.ndarray, model: str, horizon_days: float):
    lim = _sym(truth)
    err = pred - truth
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained")
    _map(axes[0], ds, truth, "BrBG", "simulated dz [m]", -lim, lim)
    axes[0].set_title("Simulated (reference)")
    _map(axes[1], ds, pred, "BrBG", "predicted dz [m]", -lim, lim)
    axes[1].set_title(f"Predicted - {model}")
    elim = _sym(err)
    _map(axes[2], ds, err, "RdBu_r", "prediction error [m]", -elim, elim)
    axes[2].set_title("Error = predicted - simulated")
    cap = (f"Seabed change over a {horizon_days:.1f}-day morphological horizon for scenario "
           f"{ds.attrs['scenario_id']}: (left) simulated by the coupled model, (centre) predicted by {model} "
           f"from the state at the start of the horizon, (right) prediction error in metres. The simulator output "
           f"is the reference; agreement here is NOT validation against real observations. {SYN}")
    return _save(fig, out), cap


def fig_model_comparison(metrics: pd.DataFrame, out: Path):
    order = list(dict.fromkeys(metrics["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, region in zip(axes, ("all", "navigation")):
        m = metrics[metrics.region == region]
        xs = np.arange(len(order))
        for j, (split, col) in enumerate((("test", "#2b6cb0"), ("ood_test", "#c05621"))):
            vals = [float(m[(m.model == o) & (m.split == split)]["rmse"].iloc[0]) if
                    len(m[(m.model == o) & (m.split == split)]) else np.nan for o in order]
            ax.bar(xs + (j - 0.5) * 0.38, vals, 0.38, color=col, label=split.replace("_", " "))
        ax.set_xticks(xs)
        ax.set_xticklabels([o.replace("_", "\n") for o in order], fontsize=7)
        ax.set_ylabel("RMSE of dz [m]")
        ax.set_title(f"Held-out RMSE - {region} cells")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    cap = ("Root-mean-square error of predicted seabed change (all horizons pooled) on held-out in-distribution "
           "test scenarios (blue) and out-of-distribution scenarios with stronger currents (orange). Left: all "
           "predicted cells; right: navigation area only. Lower is better. All models evaluated on identical "
           "rows. Reference values are synthetic simulator output.")
    return _save(fig, out), cap


def fig_feature_importance(imp: pd.DataFrame, out: Path, top: int = 12):
    d = imp.sort_values("rf_permutation_val", ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(d["feature"], d["rf_permutation_val"], color="#2b6cb0")
    ax.set_xlabel("decrease in validation R^2 when feature is shuffled [-]")
    ax.set_title("Random Forest permutation importance")
    ax.grid(axis="x", alpha=0.3)
    cap = ("Permutation feature importance of the Random Forest on the validation scenarios: the drop in R^2 when "
           "one input feature is randomly shuffled. Importance reflects what the model uses, not physical "
           "causation; correlated features share importance.")
    return _save(fig, out), cap


def fig_dredging(ds, out: Path, cut: np.ndarray, post_depth: np.ndarray, required: float, strategy: str):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    nav = ds["mask_navigation"].values.astype(bool)
    _map(axes[0], ds, np.where(nav & (cut > 0.005), cut, np.nan), "YlOrRd", "planned cut [m]", 0, None)
    axes[0].set_title(f"Dredging priority / plan - {strategy}")
    comp = np.where(nav, post_depth - required, np.nan)
    lim = max(_sym(comp, 99), 0.3)
    _map(axes[1], ds, comp, "RdYlGn", "charted depth - required [m]", -lim, lim)
    axes[1].set_title("Navigation depth compliance at end of horizon")
    for ax in axes:
        x, y = _km(ds)
        ax.contour(x, y, ds["mask_exclusion"].values, levels=[0.5], colors="black", linewidths=1.0)
    cap = (f"Left: planned dredging cut depth [m] for strategy '{strategy}' in scenario {ds.attrs['scenario_id']} "
           f"(black outline: hypothetical exclusion zone where dredging is prohibited). Right: margin between the "
           f"charted depth (below chart datum) at the end of the planning horizon and the required navigable "
           f"depth of {required:.1f} m; red cells do not comply. Evaluated on the simulated future bed. {SYN}")
    return _save(fig, out), cap


def fig_strategy_comparison(df: pd.DataFrame, out: Path):
    strat = list(dict.fromkeys(df["strategy"]))
    g = df.groupby("strategy").agg(planned=("planned_volume_m3", "mean"),
                                   short=("remaining_shortfall_volume_m3", "mean"),
                                   comp=("compliance_fraction", "mean"), cost=("total_cost_hcu", "mean")).loc[strat]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    xs = np.arange(len(strat))
    labels = [s.replace("_", "\n") for s in strat]
    axes[0].bar(xs - 0.2, g.planned / 1e3, 0.4, label="planned dredging", color="#2b6cb0")
    axes[0].bar(xs + 0.2, g.short / 1e3, 0.4, label="remaining shortfall", color="#c53030")
    axes[0].set_ylabel("volume [10^3 m^3]")
    axes[0].legend()
    axes[1].bar(xs, 100 * g.comp, color="#2f855a")
    axes[1].set_ylabel("compliant navigation cells [%]")
    axes[2].bar(xs, g.cost / 1e3, color="#744210")
    axes[2].set_ylabel("total cost [10^3 HCU, hypothetical]")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    cap = ("Dredging strategies averaged over the experiment scenarios: planned and remaining shortfall volumes, "
           "fraction of navigation cells meeting the required depth at the end of the horizon, and total cost "
           "including reactive dredging, in HYPOTHETICAL cost units (HCU) - not real prices. 'oracle_lp' uses the "
           "true simulated future and is an upper bound, not a usable strategy.")
    return _save(fig, out), cap


def fig_sensitivity(df: pd.DataFrame, out: Path, metric: str = "deposition_volume_nav_m3"):
    studies = list(dict.fromkeys(df["study"]))
    n = len(studies)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, st in zip(axes, studies):
        d = df[df.study == st]
        ax.plot(d["value"].astype(float), d[metric] / 1e3, "o-", color="#2b6cb0")
        ax.set_title(st)
        ax.set_ylabel("deposition in nav. area [10^3 m^3]")
        ax.grid(alpha=0.3)
    for ax in axes[n:]:
        ax.axis("off")
    cap = ("Sensitivity of the deposition volume in the navigation area to grid resolution (nx), CFL number, "
           "Manning n, grain size d50, critical-shear multiplier and boundary current speed (scenario S3 settings, "
           "shortened runs). One parameter varied at a time. Synthetic model output.")
    return _save(fig, out), cap


def fig_dam_break(x: np.ndarray, num: Sequence[np.ndarray], exact: np.ndarray, labels: Sequence[str],
                  xs_num: Sequence[np.ndarray], errs: Sequence[float], ns: Sequence[int], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(x, exact, "k-", lw=2, label="analytical (Ritter)")
    for xn, h, lab in zip(xs_num, num, labels):
        axes[0].plot(xn, h, "--", label=lab)
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("water depth h [m]")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_title("Dam break on a dry bed, t = 10 s")
    axes[1].loglog(ns, errs, "o-", label="L1 error")
    ref = errs[0] * (np.asarray(ns, float) / ns[0]) ** -1.0
    axes[1].loglog(ns, ref, "k:", label="1st-order slope")
    axes[1].set_xlabel("number of cells")
    axes[1].set_ylabel("mean |h_num - h_exact| [m]")
    axes[1].legend()
    axes[1].grid(alpha=0.3, which="both")
    axes[1].set_title("Grid refinement")
    cap = ("Code verification: 1-D dam break onto a dry, frictionless bed (initial depth 1 m) compared with "
           "Ritter's analytical solution at t = 10 s (left) and the L1 error versus number of cells (right). "
           "This verifies the numerical solution of the equations; it is not validation against nature.")
    return _save(fig, out), cap


def fig_timeseries(ds, out: Path):
    t = ds["time"].values / 3600
    fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(t, ds["bc_level"].values, "o-")
    axes[0].set_ylabel("boundary level [m]")
    axes[1].plot(t, ds["max_speed"].values, "o-", color="#c05621")
    axes[1].set_ylabel("max |U| [m/s]")
    nav = ds["mask_navigation"].values.astype(bool)
    dz = ds["z_b"].values - ds["z_b_initial"].values[None]
    axes[2].plot(t, [d[nav].mean() * 100 for d in dz], "o-", color="#2f855a")
    axes[2].set_ylabel("mean dz in nav. [cm]")
    axes[2].set_xlabel("hydrodynamic time [h]")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(f"Time series - {ds.attrs['scenario_id']}")
    cap = (f"Offshore boundary water level, maximum current speed and mean bed change in the navigation area at "
           f"each output snapshot for scenario {ds.attrs['scenario_id']}. {SYN}")
    return _save(fig, out), cap


def write_captions(captions: dict[str, str], path: Path) -> None:
    lines = ["# Figure captions", "", "All figures are generated by `scripts/run_experiments.py` and "
             "`scripts/validate_model.py`. Data are synthetic model output for a hypothetical port.", ""]
    for name, cap in captions.items():
        lines += [f"**{name}** - {cap}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
