"""Hypothetical port bathymetry builder.

Builds the initial bed elevation z_b [m, positive up, relative to MODEL_MSL] and the
masks that describe the port layout (harbour basin, channel, breakwaters, land,
exclusion zones). Geometry is defined in metres in ``configs/domain.yaml`` and is
evaluated at cell centres, so the same layout can be generated at any resolution
(needed for grid-refinement studies).

The layout is HYPOTHETICAL and is not a representation of any real port.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from .grid import Grid


@dataclass
class PortBathymetry:
    """Initial bed and layout masks. All arrays have shape (ny, nx)."""

    z_b: np.ndarray                      # bed elevation [m, MODEL_MSL, positive up]
    solid: np.ndarray                    # True where the cell is land/breakwater (no flow)
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    environmental_weight: np.ndarray | None = None   # 0..1 sensitivity weight [-]

    @property
    def navigation(self) -> np.ndarray:
        """Cells where a navigation depth is required (channel + entrance + basin)."""
        return self.masks["navigation"]


def _box_mask(X: np.ndarray, Y: np.ndarray, box: dict[str, float]) -> np.ndarray:
    """True for cell centres inside [x_min, x_max) x [y_min, y_max)."""
    return ((X >= box["x_min"]) & (X < box["x_max"]) & (Y >= box["y_min"]) & (Y < box["y_max"]))


def natural_profile(Y: np.ndarray, bcfg: dict[str, Any], offshore_elevation: float | None = None) -> np.ndarray:
    """Cross-shore natural bed: linear shoreface to the shoreline, then a beach slope.

    z(y) = z_off * (1 - y / y_shore)            for y <= y_shore
    z(y) = beach_slope * (y - y_shore)          for y >  y_shore (capped at land_max)
    """
    z_off = float(offshore_elevation if offshore_elevation is not None else bcfg["offshore_bed_elevation_m"])
    if z_off >= 0:
        raise ValueError("Offshore bed elevation must be negative (below MSL)")
    y_s = float(bcfg["shoreline_y_m"])
    z = np.where(Y <= y_s, z_off * (1.0 - Y / y_s), bcfg["beach_slope"] * (Y - y_s))
    return np.minimum(z, float(bcfg["land_max_elevation_m"]))


def smooth_perturbation(grid: Grid, amplitude_m: float, length_scale_m: float, seed: int) -> np.ndarray:
    """Smooth, zero-mean random bed perturbation with standard deviation ``amplitude_m`` [m]."""
    if amplitude_m <= 0:
        return np.zeros(grid.shape)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(grid.shape)
    sigma = (length_scale_m / grid.dy, length_scale_m / grid.dx)
    field_ = gaussian_filter(noise, sigma=sigma, mode="reflect")
    std = field_.std()
    if std == 0:
        return np.zeros(grid.shape)
    return amplitude_m * (field_ - field_.mean()) / std


def build_hypothetical_port(grid: Grid, domain_cfg: dict[str, Any],
                            offshore_elevation: float | None = None,
                            perturbation_amplitude: float | None = None,
                            perturbation_seed: int | None = None) -> PortBathymetry:
    """Create the hypothetical port bathymetry and masks on ``grid``.

    Parameters
    ----------
    grid : model grid
    domain_cfg : parsed ``domain.yaml``
    offshore_elevation : optional override of offshore bed elevation [m]
    perturbation_amplitude : optional override of the random perturbation std [m]
    perturbation_seed : optional override of the perturbation random seed
    """
    bcfg = domain_cfg["bathymetry"]
    X, Y = grid.meshgrid()

    z = natural_profile(Y, bcfg, offshore_elevation)
    pert_cfg = bcfg.get("perturbation", {})
    amp = float(pert_cfg.get("amplitude_m", 0.0) if perturbation_amplitude is None else perturbation_amplitude)
    seed = int(pert_cfg.get("seed", 0) if perturbation_seed is None else perturbation_seed)
    pert = smooth_perturbation(grid, amp, float(pert_cfg.get("length_scale_m", 250.0)), seed)
    seabed = z < 0
    z = np.where(seabed, z + pert, z)   # perturb only the submerged natural bed

    solid = z >= float(bcfg["solid_threshold_elevation_m"])
    land = solid.copy()

    hcfg = domain_cfg["harbour"]
    basin = _box_mask(X, Y, hcfg["basin"])
    entrance = _box_mask(X, Y, hcfg["entrance"])
    channel = _box_mask(X, Y, domain_cfg["channel"])

    # Dredged areas: basin and channel are excavated to design level (never raised).
    z = np.where(basin, float(hcfg["basin"]["bed_elevation_m"]), z)
    z = np.where(channel | entrance, np.minimum(z, float(domain_cfg["channel"]["bed_elevation_m"])), z)
    solid &= ~(basin | channel | entrance)
    land &= ~(basin | channel | entrance)

    breakwater = np.zeros(grid.shape, dtype=bool)
    for bw in hcfg.get("breakwaters", []):
        breakwater |= _box_mask(X, Y, bw)
    breakwater &= ~(entrance | channel)
    z = np.where(breakwater, float(hcfg["breakwater_crest_elevation_m"]), z)
    solid |= breakwater

    terminal = _box_mask(X, Y, hcfg["terminal"]) & solid

    exclusion = np.zeros(grid.shape, dtype=bool)
    for zone in domain_cfg.get("exclusion_zones", []):
        exclusion |= _box_mask(X, Y, zone)

    navigation = (channel | entrance | basin) & ~solid

    env_cfg = domain_cfg.get("environmental_sensitivity")
    env_w = np.zeros(grid.shape)
    if env_cfg:
        cx, cy = env_cfg["habitat_center_m"]
        r = np.hypot(X - cx, Y - cy)
        rad = float(env_cfg["habitat_radius_m"])
        decay = float(env_cfg["penalty_decay_length_m"])
        env_w = np.where(r <= rad, 1.0, np.exp(-(r - rad) / decay))

    masks = {
        "land": land, "breakwater": breakwater, "basin": basin & ~solid,
        "entrance": entrance & ~solid, "channel": channel & ~solid,
        "navigation": navigation, "exclusion": exclusion & navigation,
        "terminal": terminal, "solid": solid,
    }
    _validate_layout(z, solid, masks)
    return PortBathymetry(z_b=z.astype(float), solid=solid, masks=masks, environmental_weight=env_w)


def _validate_layout(z: np.ndarray, solid: np.ndarray, masks: dict[str, np.ndarray]) -> None:
    """Basic consistency checks of the generated layout."""
    if not np.all(np.isfinite(z)):
        raise ValueError("Bathymetry contains non-finite values")
    if masks["navigation"].sum() == 0:
        raise ValueError("Navigation area is empty - check channel/basin geometry vs grid resolution")
    if np.any(masks["navigation"] & solid):
        raise ValueError("Navigation cells overlap solid cells")
    if (~solid).sum() == 0:
        raise ValueError("No water cells in the domain")
