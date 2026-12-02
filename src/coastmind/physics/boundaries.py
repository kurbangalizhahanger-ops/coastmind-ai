"""Boundary conditions implemented with one layer of ghost cells.

Supported kinds (per domain side: 'west', 'east', 'south', 'north'):

wall            Reflective (slip) wall: ghost depth = interior depth, normal velocity
                reversed, tangential velocity kept. Zero mass flux through the face.
transmissive    Zero-gradient: ghost = interior copy. Lets waves/flow leave with
                limited reflection (not a perfectly non-reflecting condition).
water_level     Prescribed free-surface elevation eta_bc(t) [m]; ghost depth
                h_g = max(0, eta_bc - z_b); velocity zero-gradient.
inflow_velocity Prescribed velocity vector (u_bc, v_bc)(t) [m/s]; ghost depth equals the
                interior depth (zero gradient). Dry boundary cells get zero velocity.
                Optionally the speed is scaled with depth as (h / h_ref)^(2/3) (uniform-flow
                Manning scaling, U ~ h^(2/3) S^(1/2) / n), so that shallow nearshore cells do
                not receive the same velocity as deep water. ``h_ref`` = reference depth.

Forcing values are multiplied by a smooth ramp r(t) = sin^2(pi t / (2 T_ramp)) for
t < T_ramp to avoid an impulsive start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

SIDES = ("west", "east", "south", "north")
KINDS = ("wall", "transmissive", "water_level", "inflow_velocity")


class TimeSeries:
    """Scalar forcing that is either constant or piecewise linear in time.

    ``TimeSeries(0.5)`` -> constant 0.5;  ``TimeSeries([[0, 0.3], [3600, 0.9]])`` ->
    linear interpolation, held constant outside the given range.
    """

    def __init__(self, value: float | Sequence[Sequence[float]]):
        if isinstance(value, (int, float, np.floating)):
            self.times = None
            self.values = float(value)
        else:
            arr = np.asarray(value, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
                raise ValueError("Time series must be a list of [time_s, value] pairs")
            if np.any(np.diff(arr[:, 0]) <= 0):
                raise ValueError("Time series times must be strictly increasing")
            self.times = arr[:, 0]
            self.values = arr[:, 1]

    def __call__(self, t: float) -> float:
        if self.times is None:
            return float(self.values)
        return float(np.interp(t, self.times, self.values))

    @property
    def is_constant(self) -> bool:
        return self.times is None

    def max(self) -> float:
        return float(np.max(self.values))


def ramp(t: float, duration: float) -> float:
    """Smooth start-up factor in [0, 1]."""
    if duration <= 0 or t >= duration:
        return 1.0
    return float(np.sin(0.5 * np.pi * max(t, 0.0) / duration) ** 2)


@dataclass
class SideBoundary:
    kind: str = "wall"
    level: Callable[[float], float] | None = None                       # eta_bc(t) [m]
    velocity: Callable[[float], tuple[float, float]] | None = None      # (u, v)(t) [m/s]
    reference_depth: float | None = None    # depth at which the prescribed speed applies [m]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Unknown boundary kind '{self.kind}'. Use one of {KINDS}")
        if self.kind == "water_level" and self.level is None:
            raise ValueError("water_level boundary needs a level function")
        if self.kind == "inflow_velocity" and self.velocity is None:
            raise ValueError("inflow_velocity boundary needs a velocity function")


@dataclass
class BoundarySet:
    west: SideBoundary = field(default_factory=SideBoundary)
    east: SideBoundary = field(default_factory=SideBoundary)
    south: SideBoundary = field(default_factory=SideBoundary)
    north: SideBoundary = field(default_factory=SideBoundary)

    def side(self, name: str) -> SideBoundary:
        if name not in SIDES:
            raise ValueError(f"Unknown side {name}")
        return getattr(self, name)

    @classmethod
    def closed(cls) -> "BoundarySet":
        return cls()


def ghost_state(side: str, bc: SideBoundary, t: float, h_b: np.ndarray, u_b: np.ndarray,
                v_b: np.ndarray, z_b: np.ndarray, h_dry: float
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ghost-cell (h, u, v, z) for one side given the adjacent interior row/column."""
    z_g = z_b.copy()
    if bc.kind == "wall":
        h_g, u_g, v_g = h_b.copy(), u_b.copy(), v_b.copy()
        if side in ("west", "east"):
            u_g = -u_g
        else:
            v_g = -v_g
    elif bc.kind == "transmissive":
        h_g, u_g, v_g = h_b.copy(), u_b.copy(), v_b.copy()
    elif bc.kind == "water_level":
        eta_bc = bc.level(t)  # type: ignore[misc]
        h_g = np.maximum(eta_bc - z_b, 0.0)
        u_g, v_g = u_b.copy(), v_b.copy()
        dry = h_g <= h_dry
        u_g[dry] = 0.0
        v_g[dry] = 0.0
    elif bc.kind == "inflow_velocity":
        ub, vb = bc.velocity(t)  # type: ignore[misc]
        h_g = h_b.copy()
        wet = h_b > h_dry
        scale = np.ones_like(h_b)
        if bc.reference_depth:
            scale = (np.maximum(h_b, 0.0) / bc.reference_depth) ** (2.0 / 3.0)
        u_g = np.where(wet, ub * scale, 0.0)
        v_g = np.where(wet, vb * scale, 0.0)
    else:  # pragma: no cover - guarded by SideBoundary
        raise ValueError(bc.kind)
    return h_g, u_g, v_g, z_g


def build_scenario_boundaries(physics_cfg: dict, tide_amplitude: float, mean_level: TimeSeries | float,
                              current_speed: TimeSeries, current_direction_deg: float) -> BoundarySet:
    """Boundary set used by the port scenarios.

    south  -> water_level: eta(t) = mean_level(t) + A sin(2 pi t / T + phase), ramped
    north  -> wall (land)
    upstream lateral side -> inflow_velocity with speed(t) in direction ``current_direction_deg``
                             (speed defined at the reference depth, depth-scaled)
    downstream lateral side -> transmissive
    """
    tide = physics_cfg["tide"]
    period = float(tide["period_s"])
    phase = np.deg2rad(float(tide.get("phase_deg", 0.0)))
    t_ramp = float(physics_cfg["boundaries"].get("ramp_duration_s", 0.0))
    mean = mean_level if isinstance(mean_level, TimeSeries) else TimeSeries(float(mean_level))

    def level(t: float) -> float:
        return ramp(t, t_ramp) * (mean(t) + tide_amplitude * np.sin(2.0 * np.pi * t / period + phase))

    th = np.deg2rad(current_direction_deg)

    def velocity(t: float) -> tuple[float, float]:
        s = ramp(t, t_ramp) * current_speed(t)
        return s * np.cos(th), s * np.sin(th)

    h_ref = physics_cfg["boundaries"].get("inflow_reference_depth_m")
    inflow = SideBoundary("inflow_velocity", velocity=velocity,
                          reference_depth=float(h_ref) if h_ref else None)
    outflow = SideBoundary("transmissive")
    eastward = np.cos(th) >= 0.0
    return BoundarySet(
        west=inflow if eastward else outflow,
        east=outflow if eastward else inflow,
        south=SideBoundary("water_level", level=level),
        north=SideBoundary(physics_cfg["boundaries"].get("north", "wall")),
    )
