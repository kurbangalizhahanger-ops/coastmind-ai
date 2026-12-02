"""CSV export of gridded fields and tables (for spreadsheets / GIS import)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def snapshot_to_csv(ds: xr.Dataset, k: int, path: str | Path,
                    fields: tuple[str, ...] = ("h", "eta", "u", "v", "z_b", "tau_max", "qx", "qy")) -> Path:
    """Write one snapshot as a long table: x, y, field1, field2, ... (solid cells excluded)."""
    if not 0 <= k < ds.sizes["time"]:
        raise IndexError("snapshot index out of range")
    X, Y = np.meshgrid(ds["x"].values, ds["y"].values)
    keep = ~ds["mask_solid"].values.astype(bool)
    data = {"x_m": X[keep], "y_m": Y[keep]}
    for f in fields:
        data[f] = ds[f].values[k][keep]
    data["dz_b_m"] = (ds["z_b"].values[k] - ds["z_b_initial"].values)[keep]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False, float_format="%.6g")
    return path


def table_to_csv(df: pd.DataFrame, path: str | Path, float_format: str = "%.6g") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)
    return path
