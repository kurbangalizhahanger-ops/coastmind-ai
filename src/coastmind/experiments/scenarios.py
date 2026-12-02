"""Scenario definitions: named experiments (S1-S6) and sampled ML dataset scenarios."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from scipy.stats import qmc

REQUIRED_KEYS = ("tidal_amplitude_m", "current_speed_ms", "current_direction_deg", "wind_speed_ms",
                 "wind_direction_deg", "wave_height_m", "wave_period_s", "wave_direction_deg", "d50_m",
                 "manning_n", "offshore_bed_elevation_m", "perturbation_amplitude_m")


def validate_scenario(sc: dict[str, Any]) -> None:
    """Check that a scenario has every required key and physically sensible values."""
    missing = [k for k in REQUIRED_KEYS if k not in sc]
    if missing:
        raise ValueError(f"Scenario missing keys: {missing}")

    def _vals(v):
        if isinstance(v, (list, tuple)):
            return [p[1] for p in v]
        return [v]

    for key in ("tidal_amplitude_m", "current_speed_ms", "wind_speed_ms", "wave_height_m",
                "perturbation_amplitude_m"):
        if any(x < 0 for x in _vals(sc[key])):
            raise ValueError(f"{key} must be non-negative")
    if any(x <= 0 for x in _vals(sc["wave_period_s"])):
        raise ValueError("wave_period_s must be positive")
    if not 1e-5 < sc["d50_m"] < 2e-3:
        raise ValueError("d50_m outside the sand range supported by the transport formulas")
    if not 0 < sc["manning_n"] < 0.1:
        raise ValueError("manning_n outside plausible range")
    if sc["offshore_bed_elevation_m"] >= -2:
        raise ValueError("offshore_bed_elevation_m must be well below MSL")


def named_scenarios(scenarios_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return S1..S6 as plain dicts (YAML anchors already merged)."""
    out = {}
    for sid, sc in scenarios_cfg["named_scenarios"].items():
        sc = copy.deepcopy(sc)
        sc["scenario_id"] = sid
        sc.setdefault("perturbation_seed", 42)
        sc.setdefault("mean_level_m", 0.0)
        validate_scenario(sc)
        out[sid] = sc
    return out


def sample_dataset_scenarios(scenarios_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Latin-hypercube sample of in-distribution and out-of-distribution scenarios.

    In-distribution (ID): all parameters inside the configured ranges.
    Out-of-distribution (OOD): identical sampling except the current speed, which is
    drawn from ``ood_overrides`` (outside the training range).
    """
    dcfg = scenarios_cfg["dataset"]
    defaults = scenarios_cfg["defaults"]
    ranges = dcfg["ranges"]
    keys = list(ranges.keys())
    seed = int(dcfg["seed"])
    out: list[dict[str, Any]] = []

    def build(n: int, group: str, seed_offset: int, overrides: dict[str, list[float]]):
        sampler = qmc.LatinHypercube(d=len(keys), seed=seed + seed_offset)
        unit = sampler.random(n)
        rng = np.random.default_rng(seed + seed_offset + 1000)
        for i in range(n):
            sc = {k: v for k, v in defaults.items()}
            vals = {}
            for d, key in enumerate(keys):
                lo, hi = (overrides.get(key) or ranges[key])
                vals[key] = float(lo + unit[i, d] * (hi - lo))
            eastward = bool(rng.random() < 0.5)
            sc.update({
                "scenario_id": f"{group}_{i:03d}", "group": group,
                "tidal_amplitude_m": vals["tidal_amplitude_m"], "mean_level_m": vals["mean_level_m"],
                "current_speed_ms": vals["current_speed_ms"],
                "current_direction_deg": (0.0 if eastward else 180.0) + vals["current_direction_offset_deg"],
                "wind_speed_ms": vals["wind_speed_ms"], "wind_direction_deg": vals["wind_direction_deg"],
                "wave_height_m": vals["wave_height_m"], "wave_period_s": vals["wave_period_s"],
                "wave_direction_deg": 90.0 + vals["wave_direction_offset_deg"],
                "d50_m": vals["d50_m"], "manning_n": vals["manning_n"],
                "offshore_bed_elevation_m": vals["offshore_bed_elevation_m"],
                "perturbation_amplitude_m": vals["perturbation_amplitude_m"],
                "perturbation_seed": int(seed + seed_offset * 1000 + i),
            })
            validate_scenario(sc)
            out.append(sc)

    build(int(dcfg["n_in_distribution"]), "id", 0, {})
    build(int(dcfg["n_out_of_distribution"]), "ood", 1, dcfg.get("ood_overrides", {}))
    return out


def scenario_scalar(sc: dict[str, Any], key: str, t: float | None = None) -> float:
    """Value of a (possibly time-varying) scenario entry; mean over time if ``t`` is None."""
    v = sc[key]
    if isinstance(v, (list, tuple)):
        arr = np.asarray(v, dtype=float)
        if t is None:
            return float(np.trapezoid(arr[:, 1], arr[:, 0]) / (arr[-1, 0] - arr[0, 0]))
        return float(np.interp(t, arr[:, 0], arr[:, 1]))
    return float(v)
