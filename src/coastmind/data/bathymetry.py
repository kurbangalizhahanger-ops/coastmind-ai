"""Readers for external bathymetry (for future use with real data).

Supported formats
-----------------
* ESRI ASCII grid (.asc)           - pure Python reader (no GDAL needed)
* XYZ text/CSV soundings (.xyz/.csv) - columns x, y, z
* NetCDF grids (.nc)               - e.g. GEBCO-style grids with lon/lat or x/y and an elevation variable
* GeoTIFF (.tif)                   - only if the optional ``rasterio`` package is installed

Every reader returns a ``RasterBathymetry`` together with ``BathymetryMetadata``.
Use ``to_model_grid`` to transform, check datums and interpolate onto the model grid.

Data sources worth investigating for real sites (check coverage, resolution and licence
before use; global grids such as GEBCO are typically too coarse for harbour-scale work
and do not resolve dredged channels):
    GEBCO global grid            https://www.gebco.net/
    NOAA NCEI bathymetry         https://www.ncei.noaa.gov/products/bathymetry
    Copernicus Marine Service    https://marine.copernicus.eu/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..physics.grid import Grid
from .metadata import BathymetryMetadata, DatumRegistry
from .preprocessing import fill_missing_nearest, interpolate_points_to_grid, to_elevation
from .validation import check_datum_compatibility, validate_grid_array


@dataclass
class RasterBathymetry:
    x: np.ndarray          # cell-centre x (or lon) coordinates, 1-D
    y: np.ndarray          # cell-centre y (or lat) coordinates, 1-D, increasing
    z: np.ndarray          # values, shape (len(y), len(x)); NaN = missing


def read_esri_ascii(path: str | Path) -> RasterBathymetry:
    """Read an ESRI ASCII grid. Rows in the file run north -> south; output y is increasing."""
    path = Path(path)
    header = {}
    with path.open("r", encoding="utf-8") as fh:
        for _ in range(6):
            pos = fh.tell()
            line = fh.readline()
            key, *val = line.split()
            if key.lower() not in ("ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
                                   "cellsize", "nodata_value"):
                fh.seek(pos)
                break
            header[key.lower()] = float(val[0])
        data = np.loadtxt(fh, dtype=float)
    ncols, nrows, cs = int(header["ncols"]), int(header["nrows"]), header["cellsize"]
    if data.shape != (nrows, ncols):
        raise ValueError(f"ASCII grid body {data.shape} does not match header ({nrows}, {ncols})")
    x0 = header.get("xllcenter", header.get("xllcorner", 0.0) + 0.5 * cs)
    y0 = header.get("yllcenter", header.get("yllcorner", 0.0) + 0.5 * cs)
    nodata = header.get("nodata_value")
    if nodata is not None:
        data[data == nodata] = np.nan
    return RasterBathymetry(x=x0 + cs * np.arange(ncols), y=y0 + cs * np.arange(nrows), z=data[::-1, :].copy())


def write_esri_ascii(path: str | Path, raster: RasterBathymetry, nodata: float = -9999.0) -> None:
    """Write a regular raster as ESRI ASCII grid (square cells required)."""
    cs = float(raster.x[1] - raster.x[0])
    if not np.isclose(cs, raster.y[1] - raster.y[0]):
        raise ValueError("ESRI ASCII grids need square cells")
    z = np.where(np.isfinite(raster.z), raster.z, nodata)[::-1, :]
    with Path(path).open("w", encoding="utf-8") as fh:
        fh.write(f"ncols {len(raster.x)}\nnrows {len(raster.y)}\nxllcenter {raster.x[0]}\n"
                 f"yllcenter {raster.y[0]}\ncellsize {cs}\nNODATA_value {nodata}\n")
        np.savetxt(fh, z, fmt="%.3f")


def read_xyz(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read scattered soundings with columns x, y, z (whitespace or comma separated)."""
    df = pd.read_csv(path, sep=None, engine="python", comment="#", header=None)
    if df.shape[1] < 3:
        raise ValueError("XYZ file needs at least three columns")
    if not np.issubdtype(df.dtypes.iloc[0], np.number):  # header row present
        df = pd.read_csv(path, sep=None, engine="python", comment="#")
    arr = df.iloc[:, :3].to_numpy(dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def read_netcdf_grid(path: str | Path, var: str | None = None) -> RasterBathymetry:
    """Read a 2-D gridded NetCDF (variable auto-detected among elevation/z/depth/Band1)."""
    import xarray as xr
    with xr.open_dataset(path) as ds:
        if var is None:
            for cand in ("elevation", "z", "depth", "Band1", "bathymetry"):
                if cand in ds:
                    var = cand
                    break
        if var is None:
            raise KeyError(f"No elevation variable found in {path}; pass var=...")
        da = ds[var].squeeze()
        xname = next(d for d in da.dims if d.lower() in ("x", "lon", "longitude"))
        yname = next(d for d in da.dims if d.lower() in ("y", "lat", "latitude"))
        da = da.transpose(yname, xname).sortby(yname)
        return RasterBathymetry(x=da[xname].values.astype(float), y=da[yname].values.astype(float),
                                z=da.values.astype(float))


def read_geotiff(path: str | Path) -> RasterBathymetry:
    """Read a single-band GeoTIFF (requires the optional ``rasterio`` package)."""
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("Reading GeoTIFF needs rasterio: pip install -e .[geo]") from exc
    with rasterio.open(path) as src:
        z = src.read(1).astype(float)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        t = src.transform
        x = t.c + t.a * (np.arange(src.width) + 0.5)
        y = t.f + t.e * (np.arange(src.height) + 0.5)
    order = np.argsort(y)
    return RasterBathymetry(x=x, y=y[order], z=z[order, :])


def to_model_grid(raster: RasterBathymetry, meta: BathymetryMetadata, grid: Grid,
                  registry: DatumRegistry, target_datum: str = "MODEL_MSL",
                  origin_world: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Convert raster values to model bed elevation on ``grid``.

    Steps: (1) datum check & offset, (2) depth -> elevation sign convention,
    (3) model-cell centres -> raster coordinates (rotation/translation),
    (4) linear interpolation, nearest fill outside the data hull.
    Returns (z_b [m, target datum], extrapolated_mask).
    """
    offset = check_datum_compatibility(meta, target_datum, registry)
    z = to_elevation(raster.z, meta.positive) + offset
    X, Y = grid.meshgrid()
    xw, yw = grid.local_to_world(X, Y, origin_world)
    Xs, Ys = np.meshgrid(raster.x, raster.y)
    ok = np.isfinite(z)
    zi, filled = interpolate_points_to_grid(Xs[ok], Ys[ok], z[ok], xw[0, :], yw[:, 0]) \
        if grid.rotation_deg == 0 else _interp_rotated(Xs[ok], Ys[ok], z[ok], xw, yw)
    zi = fill_missing_nearest(zi)
    validate_grid_array(zi, "bathymetry", grid.shape, valid_range=(-11000.0, 9000.0))
    return zi, filled


def _interp_rotated(xp, yp, zp, xw, yw):
    from scipy.interpolate import griddata
    z = griddata((xp, yp), zp, (xw, yw), method="linear")
    filled = ~np.isfinite(z)
    if filled.any():
        z = np.where(filled, griddata((xp, yp), zp, (xw, yw), method="nearest"), z)
    return z, filled
