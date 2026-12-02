"""JSON export for the browser digital twin (schema documented in docs/json_schema.md).

Large 2-D arrays are stored compactly as little-endian int16 encoded in base64:
    value = int16 * scale            (missing values use the sentinel -32768 -> null)
with ``scale`` chosen per field so the largest |value| maps to ~32000. Arrays are
row-major with index = j * nx + i, j counting from the OFFSHORE (south, y = 0) row.
"""

from __future__ import annotations

import base64
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from .. import __version__

SCHEMA_VERSION = "1.0"
MISSING = -32768


def encode_array(arr: np.ndarray, units: str, min_scale: float = 1e-9) -> dict[str, Any]:
    """Quantise a float array to int16 + scale and base64-encode it."""
    a = np.asarray(arr, dtype=float)
    finite = np.isfinite(a)
    amax = float(np.abs(a[finite]).max()) if finite.any() else 0.0
    scale = max(amax / 32000.0, min_scale)
    # round scale to 3 significant digits for readability
    scale = float(f"{scale:.3g}")
    q = np.full(a.shape, MISSING, dtype="<i2")
    q[finite] = np.clip(np.round(a[finite] / scale), -32767, 32767).astype("<i2")
    return {"encoding": "int16-base64-le", "scale": scale, "units": units, "missing": MISSING,
            "data": base64.b64encode(q.tobytes(order="C")).decode("ascii")}


def decode_array(obj: dict[str, Any], shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`encode_array` (used in tests and notebooks)."""
    if obj.get("encoding") != "int16-base64-le":
        raise ValueError(f"Unsupported encoding {obj.get('encoding')}")
    q = np.frombuffer(base64.b64decode(obj["data"]), dtype="<i2").astype(float).reshape(shape)
    out = q * obj["scale"]
    out[q == obj["missing"]] = np.nan
    return out


def encode_mask(mask: np.ndarray) -> str:
    """Boolean mask as a compact string of '0'/'1' characters (row-major)."""
    return "".join("1" if b else "0" for b in np.asarray(mask, bool).ravel())


def _clean(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(f"{float(v):.7g}")  # significant digits, keeps tiny scales
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def scenario_to_json(ds: xr.Dataset, scenario_meta: dict[str, Any], cfgs: dict, ai_block: dict[str, Any] | None,
                     dredging_block: dict[str, Any] | None) -> dict[str, Any]:
    """Build the JSON document for one scenario."""
    nt, ny, nx = ds["z_b"].shape
    solid = ds["mask_solid"].values.astype(bool)
    fields_spec = {
        "eta": ("m", "free-surface elevation (MODEL_MSL)"),
        "h": ("m", "water depth"),
        "u": ("m/s", "depth-averaged velocity x"), "v": ("m/s", "depth-averaged velocity y"),
        "z_b": ("m", "bed elevation (MODEL_MSL)"),
        "tau_max": ("Pa", "maximum wave-current bed shear stress"),
        "q_mag": ("m^2/s", "sediment transport rate magnitude"),
        "hs_local": ("m", "local significant wave height (parametric)"),
    }
    fields: dict[str, Any] = {}
    for name, (units, desc) in fields_spec.items():
        frames = []
        for k in range(nt):
            if name == "q_mag":
                a = np.hypot(ds["qx"].values[k], ds["qy"].values[k])
            else:
                a = ds[name].values[k]
            a = np.where(solid, np.nan, a) if name != "z_b" else a
            frames.append(a)
        stack = np.stack(frames)
        enc = encode_array(stack, units)
        enc["description"] = desc
        enc["shape"] = [nt, ny, nx]
        fields[name] = enc
    masks = {k[5:]: encode_mask(ds[k].values) for k in ds.data_vars if k.startswith("mask_")}
    dom = cfgs["domain"]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "project": "CoastMind AI",
        "project_version": __version__,
        "simulation_id": f"{ds.attrs['scenario_id']}-{ds.attrs.get('n_steps', 0)}",
        "scenario_id": ds.attrs["scenario_id"],
        "description": scenario_meta.get("description", ""),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_nature": "SYNTHETIC - numerical model output for a HYPOTHETICAL port; not observations",
        "grid": {"nx": nx, "ny": ny, "dx_m": float(ds.attrs["grid_dx_m"]), "dy_m": float(ds.attrs["grid_dy_m"]),
                 "x0_m": float(ds["x"].values[0] - ds.attrs["grid_dx_m"] / 2),
                 "y0_m": float(ds["y"].values[0] - ds.attrs["grid_dy_m"] / 2),
                 "index_order": "row-major, index = j*nx + i, j=0 is the offshore (south) row"},
        "coordinate_system": {"horizontal": dom["reference_systems"]["horizontal_crs"],
                              "vertical_datum": dom["reference_systems"]["vertical_datum"],
                              "chart_datum_below_msl_m": dom["reference_systems"]["chart_datum_below_msl_m"],
                              "z_positive": "up"},
        "time": {"hydro_time_s": ds["time"].values.tolist(), "morph_time_s": ds["morph_time"].values.tolist(),
                 "morfac": float(ds.attrs["morfac"]), "spinup_s": float(ds.attrs["spinup_s"])},
        "forcing": {
            "tidal_amplitude_m": float(ds.attrs["tidal_amplitude_m"]),
            "current_direction_deg": float(ds.attrs["current_direction_deg"]),
            "wind_direction_deg": float(ds.attrs["wind_direction_deg"]),
            "wave_direction_deg": float(ds.attrs["wave_direction_deg"]),
            "series": {"boundary_level_m": ds["bc_level"].values.tolist(),
                       "current_speed_ms": ds["f_current_speed"].values.tolist(),
                       "wind_speed_ms": ds["f_wind_speed"].values.tolist(),
                       "wave_height_m": ds["f_wave_height"].values.tolist(),
                       "wave_period_s": ds["f_wave_period"].values.tolist()},
            "direction_convention": "degrees counter-clockwise from +x, direction travelled TOWARD",
        },
        "sediment": {"d50_m": float(ds.attrs["d50_m"]), "porosity": float(ds.attrs["porosity"]),
                     "rho_s_kgm3": float(ds.attrs["rho_s"]), "theta_cr": float(ds.attrs["theta_cr"]),
                     "transport_formula": ds.attrs["transport_formula"],
                     "settling_velocity_ms": float(ds.attrs["settling_velocity_ms"])},
        "bathymetry": {"z_b_initial": encode_array(ds["z_b_initial"].values, "m")},
        "masks": masks,
        "fields": fields,
        "diagnostics": {"water_mass_error_m3": ds["water_mass_error"].values.tolist(),
                        "sediment_mass_error_m3": ds["sediment_mass_error"].values.tolist()},
        "ai_predictions": ai_block,
        "dredging": dredging_block,
    }
    return _clean(doc)


def write_json(doc: dict[str, Any], path: str | Path) -> int:
    """Write compact JSON; returns the file size in bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False)
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size


def write_manifest(entries: list[dict[str, Any]], path: str | Path, extra: dict[str, Any] | None = None) -> None:
    doc = {"schema_version": SCHEMA_VERSION, "project": "CoastMind AI", "project_version": __version__,
           "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "data_nature": "SYNTHETIC model output for a HYPOTHETICAL port", "scenarios": entries}
    if extra:
        doc.update(extra)
    Path(path).write_text(json.dumps(_clean(doc), indent=2, allow_nan=False), encoding="utf-8")
