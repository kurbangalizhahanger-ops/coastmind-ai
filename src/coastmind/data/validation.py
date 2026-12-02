"""Validation of gridded input data and metadata compatibility."""

from __future__ import annotations

import numpy as np

from .metadata import BathymetryMetadata, DatumRegistry


class DataValidationError(ValueError):
    """Raised when input data are inconsistent or physically implausible."""


def validate_grid_array(arr: np.ndarray, name: str, shape: tuple[int, int] | None = None,
                        allow_nan: bool = False, valid_range: tuple[float, float] | None = None) -> None:
    """Shape, finiteness and range checks for a 2-D array."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise DataValidationError(f"{name} must be 2-D, got {arr.ndim}-D")
    if shape is not None and arr.shape != shape:
        raise DataValidationError(f"{name} has shape {arr.shape}, expected {shape}")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise DataValidationError(f"{name} contains NaN/inf ({np.sum(~np.isfinite(arr))} cells)")
    if valid_range is not None:
        finite = arr[np.isfinite(arr)]
        if finite.size and (finite.min() < valid_range[0] or finite.max() > valid_range[1]):
            raise DataValidationError(f"{name} outside plausible range {valid_range}: "
                                      f"[{finite.min():.2f}, {finite.max():.2f}]")


def check_datum_compatibility(meta: BathymetryMetadata, target_datum: str, registry: DatumRegistry) -> float:
    """Return the offset needed to bring ``meta`` data to ``target_datum`` or raise."""
    problems = meta.validate()
    if problems:
        raise DataValidationError("Invalid metadata: " + "; ".join(problems))
    return registry.offset(meta.vertical_datum, target_datum)


def check_same_horizontal_crs(*metas: BathymetryMetadata) -> None:
    crs = {m.horizontal_crs for m in metas}
    if len(crs) > 1:
        raise DataValidationError(f"Datasets use different horizontal CRS {crs}; reproject before combining")
