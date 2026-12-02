"""Structured rectangular computational grid and coordinate transforms.

The model uses a cell-centred finite-volume grid. Array index convention is
``array[j, i]`` with ``j`` the row (y direction) and ``i`` the column (x direction).

Local model frame: x alongshore (m), y cross-shore (m, positive towards land).
A rotation + translation maps local coordinates to a projected "world" frame
(for example UTM eastings/northings) when real data are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # mean Earth radius [m] (IUGG)


@dataclass(frozen=True)
class Grid:
    """Uniform rectangular grid.

    Attributes
    ----------
    nx, ny : number of cells in x and y [-]
    dx, dy : cell size [m]
    x0, y0 : local coordinates of the south-west domain corner [m]
    rotation_deg : rotation of the local x-axis from the world x-axis (counter-clockwise) [deg]
    """

    nx: int
    ny: int
    dx: float
    dy: float
    x0: float = 0.0
    y0: float = 0.0
    rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        if int(self.nx) != self.nx or int(self.ny) != self.ny:
            raise ValueError("nx and ny must be integers")
        if self.nx < 3 or self.ny < 3:
            raise ValueError(f"Grid must have at least 3x3 cells, got {self.nx}x{self.ny}")
        if not (self.dx > 0 and self.dy > 0):
            raise ValueError(f"Cell sizes must be positive, got dx={self.dx}, dy={self.dy}")

    # ------------------------------------------------------------------ geometry
    @property
    def shape(self) -> tuple[int, int]:
        """Array shape (ny, nx)."""
        return (self.ny, self.nx)

    @property
    def cell_area(self) -> float:
        """Plan area of one cell [m^2]."""
        return self.dx * self.dy

    @property
    def length_x(self) -> float:
        return self.nx * self.dx

    @property
    def length_y(self) -> float:
        return self.ny * self.dy

    @property
    def x_centers(self) -> np.ndarray:
        """Cell-centre x coordinates, shape (nx,) [m]."""
        return self.x0 + (np.arange(self.nx) + 0.5) * self.dx

    @property
    def y_centers(self) -> np.ndarray:
        """Cell-centre y coordinates, shape (ny,) [m]."""
        return self.y0 + (np.arange(self.ny) + 0.5) * self.dy

    @property
    def x_faces(self) -> np.ndarray:
        return self.x0 + np.arange(self.nx + 1) * self.dx

    @property
    def y_faces(self) -> np.ndarray:
        return self.y0 + np.arange(self.ny + 1) * self.dy

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        """Cell-centre coordinate arrays (X, Y), each shape (ny, nx) [m]."""
        return np.meshgrid(self.x_centers, self.y_centers)

    def index_of(self, x: float, y: float) -> tuple[int, int]:
        """Return (j, i) of the cell containing local point (x, y)."""
        i = int(np.floor((x - self.x0) / self.dx))
        j = int(np.floor((y - self.y0) / self.dy))
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise ValueError(f"Point ({x}, {y}) lies outside the grid")
        return j, i

    def with_resolution(self, nx: int, ny: int | None = None) -> "Grid":
        """Same physical extent, different number of cells (for grid refinement)."""
        ny = nx if ny is None else ny
        return Grid(nx=nx, ny=ny, dx=self.length_x / nx, dy=self.length_y / ny,
                    x0=self.x0, y0=self.y0, rotation_deg=self.rotation_deg)

    # ---------------------------------------------------------- transformations
    def local_to_world(self, x: np.ndarray, y: np.ndarray, origin_world: tuple[float, float] = (0.0, 0.0)
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate local (x, y) by ``rotation_deg`` and translate by ``origin_world`` [m]."""
        th = np.deg2rad(self.rotation_deg)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        xw = origin_world[0] + x * np.cos(th) - y * np.sin(th)
        yw = origin_world[1] + x * np.sin(th) + y * np.cos(th)
        return xw, yw

    def world_to_local(self, xw: np.ndarray, yw: np.ndarray, origin_world: tuple[float, float] = (0.0, 0.0)
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse of :meth:`local_to_world`."""
        th = np.deg2rad(self.rotation_deg)
        dxw = np.asarray(xw, dtype=float) - origin_world[0]
        dyw = np.asarray(yw, dtype=float) - origin_world[1]
        x = dxw * np.cos(th) + dyw * np.sin(th)
        y = -dxw * np.sin(th) + dyw * np.cos(th)
        return x, y

    def to_dict(self) -> dict[str, Any]:
        return {"nx": self.nx, "ny": self.ny, "dx": self.dx, "dy": self.dy,
                "x0": self.x0, "y0": self.y0, "rotation_deg": self.rotation_deg}

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Grid":
        """Build from the ``grid`` block of ``domain.yaml`` (or the full domain config)."""
        g = cfg.get("grid", cfg)
        return cls(nx=int(g["nx"]), ny=int(g["ny"]), dx=float(g["dx"]), dy=float(g["dy"]),
                   x0=float(g.get("x0", 0.0)), y0=float(g.get("y0", 0.0)),
                   rotation_deg=float(g.get("rotation_deg", 0.0)))


def lonlat_to_local_m(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection of geographic coordinates to metres around (lon0, lat0).

    Accuracy: adequate for small domains (a few km), where the error is far below the
    grid spacing. For larger areas use a proper map projection (e.g. UTM via pyproj).
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if np.any(np.abs(lat) > 90):
        raise ValueError("Latitude outside [-90, 90]")
    x = np.deg2rad(lon - lon0) * EARTH_RADIUS_M * np.cos(np.deg2rad(lat0))
    y = np.deg2rad(lat - lat0) * EARTH_RADIUS_M
    return x, y


def local_m_to_lonlat(x: np.ndarray, y: np.ndarray, lon0: float, lat0: float
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`lonlat_to_local_m`."""
    lat = lat0 + np.rad2deg(np.asarray(y, dtype=float) / EARTH_RADIUS_M)
    lon = lon0 + np.rad2deg(np.asarray(x, dtype=float) / (EARTH_RADIUS_M * np.cos(np.deg2rad(lat0))))
    return lon, lat
