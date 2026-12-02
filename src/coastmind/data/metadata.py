"""Metadata for bathymetric datasets: reference systems, provenance and data nature.

Vertical datums must never be mixed silently. A dataset can only be combined with the
model (MODEL_MSL) if its vertical datum is MODEL_MSL or a documented offset to it is
registered in ``DatumRegistry``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_NATURES = ("synthetic", "observed", "model_output", "compiled_grid")


@dataclass
class BathymetryMetadata:
    name: str
    source: str                      # organisation / URL / "CoastMind synthetic generator"
    nature: str                      # one of VALID_NATURES
    horizontal_crs: str              # e.g. "EPSG:32650" or "LOCAL:..."
    vertical_datum: str              # e.g. "MSL", "LAT", "EGM2008", "MODEL_MSL"
    units: str = "m"
    positive: str = "up"             # "up" = elevations (seabed negative); "down" = depths
    resolution_m: float | None = None
    licence: str = "unknown"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Return a list of problems (empty list = valid)."""
        problems = []
        if self.nature not in VALID_NATURES:
            problems.append(f"nature '{self.nature}' not in {VALID_NATURES}")
        if self.positive not in ("up", "down"):
            problems.append("positive must be 'up' or 'down'")
        if self.units != "m":
            problems.append("only metres are supported")
        if not self.horizontal_crs:
            problems.append("horizontal_crs is required")
        if not self.vertical_datum:
            problems.append("vertical_datum is required")
        if self.resolution_m is not None and self.resolution_m <= 0:
            problems.append("resolution_m must be positive")
        return problems

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "BathymetryMetadata":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class DatumRegistry:
    """Known vertical offsets: z_in_target = z_in_source + offset [m]."""

    def __init__(self) -> None:
        self._offsets: dict[tuple[str, str], float] = {}

    def register(self, source: str, target: str, offset_m: float, reference: str) -> None:
        """Register a documented transformation (``reference`` must say where it comes from)."""
        if not reference:
            raise ValueError("A datum transformation needs a documented reference")
        self._offsets[(source, target)] = float(offset_m)
        self._offsets[(target, source)] = -float(offset_m)

    def offset(self, source: str, target: str) -> float:
        if source == target:
            return 0.0
        try:
            return self._offsets[(source, target)]
        except KeyError as exc:
            raise ValueError(f"No documented transformation from vertical datum '{source}' to '{target}'. "
                             "Combining them would be invalid.") from exc
