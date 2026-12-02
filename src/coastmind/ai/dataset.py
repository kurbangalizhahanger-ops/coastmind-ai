"""Tabular ML dataset built from scenario NetCDF files, with leakage-safe splits.

Splitting rule: whole SCENARIOS are assigned to train / validation / test. Cells from
one simulation never appear in two splits, so spatially and temporally correlated
neighbours cannot leak between training and testing. Out-of-distribution (OOD)
scenarios (current speed outside the training range) form a second, harder test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ..experiments.runner import load_dataset
from .preprocessing import FEATURES, TARGET, feature_matrix, morph_dt, prediction_mask, snapshot_feature_grids

META_COLS = ["scenario_id", "k", "m", "j", "i", "in_nav"]


@dataclass
class SplitAssignment:
    train: list[str]
    validation: list[str]
    test: list[str]
    ood_test: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {"train": self.train, "validation": self.validation, "test": self.test, "ood_test": self.ood_test}


def split_scenarios(scenario_ids: Iterable[str], fractions: dict[str, float], seed: int) -> SplitAssignment:
    """Assign scenario ids (not cells) to splits. Ids starting with 'ood_' go to ``ood_test``."""
    ids = sorted(scenario_ids)
    ood = [s for s in ids if s.startswith("ood_")]
    idd = [s for s in ids if not s.startswith("ood_")]
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(idd))
    n = len(perm)
    n_test = max(1, int(round(fractions["test"] * n)))
    n_val = max(1, int(round(fractions["validation"] * n)))
    if n - n_test - n_val < 1:
        raise ValueError("Not enough scenarios for a train/validation/test split")
    test = sorted(perm[:n_test])
    val = sorted(perm[n_test:n_test + n_val])
    train = sorted(perm[n_test + n_val:])
    return SplitAssignment(train=train, validation=val, test=test, ood_test=ood)


def samples_from_dataset(ds, horizons: list[int], cells_per_snapshot: int | None, rng: np.random.Generator,
                         nav_cells_per_snapshot: int | None = None, slope_coef: float = 1.6,
                         k_min: int = 1) -> pd.DataFrame:
    """Build rows (features + target + meta) for one scenario.

    cells_per_snapshot : number of random predicted cells per (k, m); None = all cells.
    nav_cells_per_snapshot : extra random cells drawn from the navigation area (helps the
        model see the region that matters for dredging); None = no extra sampling.
    """
    sid = str(ds.attrs["scenario_id"])
    nav = ds["mask_navigation"].values.astype(bool)
    n_t = ds.sizes["time"]
    frames = []
    for k in range(k_min, n_t):
        horizons_k = [m for m in horizons if k + m < n_t]
        if not horizons_k:
            continue
        grids = snapshot_feature_grids(ds, k, slope_coef)
        mask = prediction_mask(ds, k)
        jj, ii = np.nonzero(mask)
        if cells_per_snapshot is not None and cells_per_snapshot < jj.size:
            sel = rng.choice(jj.size, size=cells_per_snapshot, replace=False)
            if nav_cells_per_snapshot:
                nav_idx = np.nonzero(nav[jj, ii])[0]
                extra = rng.choice(nav_idx, size=min(nav_cells_per_snapshot, nav_idx.size), replace=False)
                sel = np.unique(np.concatenate([sel, extra]))
            jj, ii = jj[sel], ii[sel]
        z_now = ds["z_b"].values[k]
        for m in horizons_k:
            X = feature_matrix(grids, (jj, ii), morph_dt(ds, k, m))
            y = (ds["z_b"].values[k + m] - z_now)[jj, ii].astype(np.float32)
            df = pd.DataFrame(X, columns=FEATURES)
            df[TARGET] = y
            df["scenario_id"] = sid
            df["k"] = k
            df["m"] = m
            df["j"] = jj
            df["i"] = ii
            df["in_nav"] = nav[jj, ii]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FEATURES + [TARGET] + META_COLS)


def build_split_table(files: list[Path], horizons: list[int], cells_per_snapshot: int | None, seed: int,
                      nav_cells_per_snapshot: int | None = None, slope_coef: float = 1.6) -> pd.DataFrame:
    """Concatenate samples from several scenario files (deterministic given ``seed``)."""
    rng = np.random.default_rng(seed)
    frames = []
    for f in files:
        ds = load_dataset(f)
        frames.append(samples_from_dataset(ds, horizons, cells_per_snapshot, rng, nav_cells_per_snapshot,
                                           slope_coef))
    if not frames:
        raise ValueError("No scenario files given")
    return pd.concat(frames, ignore_index=True)


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    """Save a sample table as compressed NPZ (no extra dependency such as pyarrow)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for c in df.columns:
        col = df[c]
        if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col):
            arrays[c] = col.to_numpy()
        else:  # strings -> fixed-width unicode (loadable without pickle)
            arrays[c] = np.asarray(col.astype(str).tolist(), dtype="U")
    np.savez_compressed(path, **arrays)


def load_table(path: str | Path) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as data:
        return pd.DataFrame({k: data[k] for k in data.files})


def xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix and target vector from a sample table."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"Sample table missing columns {missing}")
    return df[FEATURES].to_numpy(np.float32), df[TARGET].to_numpy(np.float32)
