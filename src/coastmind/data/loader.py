"""Convenience loaders for configurations, scenario outputs and result tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import xarray as xr

from ..config import PROJECT_ROOT, load_all_configs
from ..experiments.runner import load_dataset

SCENARIO_DIR = PROJECT_ROOT / "data" / "synthetic" / "scenarios"
EXPERIMENT_DIR = PROJECT_ROOT / "results" / "scenarios"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"


def list_scenarios(directory: str | Path = SCENARIO_DIR) -> list[str]:
    """Scenario ids available as NetCDF files in ``directory``."""
    return sorted(p.stem for p in Path(directory).glob("*.nc"))


def load_scenario(scenario_id: str, directory: str | Path | None = None) -> xr.Dataset:
    """Load a dataset or experiment scenario by id (searches both result folders)."""
    dirs = [Path(directory)] if directory else [EXPERIMENT_DIR, SCENARIO_DIR]
    for d in dirs:
        path = d / f"{scenario_id}.nc"
        if path.exists():
            return load_dataset(path)
    raise FileNotFoundError(f"Scenario '{scenario_id}' not found in {[str(d) for d in dirs]}")


def load_table(name: str) -> pd.DataFrame:
    """Load a results table, e.g. ``load_table('model_metrics')``."""
    path = TABLE_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the corresponding script first")
    return pd.read_csv(path)


__all__ = ["load_all_configs", "list_scenarios", "load_scenario", "load_table"]
