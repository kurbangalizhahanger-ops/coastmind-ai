"""Run one scenario end-to-end and save the result as NetCDF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import xarray as xr

from ..config import load_all_configs
from ..morphodynamics import Forcing, ModelOptions, MorphodynamicModel
from ..physics.bathymetry import build_hypothetical_port
from ..physics.grid import Grid


def model_options_from_configs(cfgs: dict[str, dict], sc: dict[str, Any], **overrides) -> ModelOptions:
    """Combine physics/sediment configs with scenario values into ModelOptions."""
    sim = cfgs["physics"]["simulation"]
    sed = cfgs["sediment"]
    opts = ModelOptions(
        manning_n=float(sc.get("manning_n", cfgs["physics"]["friction"]["manning_n"])),
        d50=float(sc.get("d50_m", sed["sediment"]["d50_m"])),
        theta_cr_factor=float(sed["transport"].get("theta_cr_factor", 1.0)),
        formula=str(sed["transport"]["formula"]),
        morfac=float(sed["morphology"]["morfac"]),
        morphology=bool(sed["morphology"].get("enabled", True)),
        suspended=bool(sed["suspended"].get("enabled", False)),
        spinup_s=float(sim["spinup_s"]), duration_s=float(sim["duration_s"]),
        output_interval_s=float(sim["output_interval_s"]),
    )
    for k, v in overrides.items():
        if not hasattr(opts, k):
            raise ValueError(f"Unknown model option '{k}'")
        setattr(opts, k, v)
    return opts


def build_model(sc: dict[str, Any], cfgs: dict[str, dict] | None = None, nx: int | None = None,
                **option_overrides) -> MorphodynamicModel:
    """Create a ready-to-run MorphodynamicModel for scenario dict ``sc``."""
    cfgs = cfgs or load_all_configs()
    grid = Grid.from_config(cfgs["domain"])
    if nx is not None:
        grid = grid.with_resolution(nx)
    bathy = build_hypothetical_port(grid, cfgs["domain"],
                                    offshore_elevation=float(sc["offshore_bed_elevation_m"]),
                                    perturbation_amplitude=float(sc["perturbation_amplitude_m"]),
                                    perturbation_seed=int(sc.get("perturbation_seed", 42)))
    opts = model_options_from_configs(cfgs, sc, **option_overrides)
    meta = {k: v for k, v in sc.items() if isinstance(v, (int, float, str))}
    return MorphodynamicModel(grid, bathy, cfgs["physics"], cfgs["sediment"], Forcing.from_scenario(sc), opts,
                              scenario_id=str(sc.get("scenario_id", "scenario")), scenario_meta=meta)


def run_scenario(sc: dict[str, Any], out_path: str | Path | None = None, cfgs: dict[str, dict] | None = None,
                 nx: int | None = None, verbose: bool = False, **option_overrides) -> xr.Dataset:
    """Run a scenario; optionally write NetCDF (scipy engine, NetCDF3) and a JSON sidecar."""
    model = build_model(sc, cfgs, nx=nx, **option_overrides)
    ds = model.run(verbose=verbose)
    ds.attrs["scenario_json"] = json.dumps(sc)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_dataset(ds, out_path)
    return ds


def save_dataset(ds: xr.Dataset, path: str | Path) -> None:
    """Write NetCDF with the pure-Python scipy backend (no netCDF4 C library needed)."""
    path = Path(path)
    tmp = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp, engine="scipy")
    tmp.replace(path)


def load_dataset(path: str | Path) -> xr.Dataset:
    """Open a saved scenario NetCDF fully into memory."""
    with xr.open_dataset(path, engine="scipy") as ds:
        return ds.load()
