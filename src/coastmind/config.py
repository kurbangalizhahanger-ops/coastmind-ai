"""Configuration loading (YAML) with simple deep-merge support."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_NAMES = ("domain", "physics", "sediment", "scenarios", "experiments")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return a dictionary (empty dict for empty files)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` values replace ``base`` values recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load one named configuration file, e.g. ``load_config("physics")``."""
    if name not in CONFIG_NAMES:
        raise ValueError(f"Unknown configuration '{name}'. Expected one of {CONFIG_NAMES}.")
    directory = Path(config_dir) if config_dir else CONFIG_DIR
    return load_yaml(directory / f"{name}.yaml")


def load_all_configs(config_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load every configuration file into a dict keyed by name."""
    return {name: load_config(name, config_dir) for name in CONFIG_NAMES}
