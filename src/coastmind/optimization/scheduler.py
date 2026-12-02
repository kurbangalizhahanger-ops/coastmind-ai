"""Turn a dredge plan (cut depth per cell) into an ordered work schedule.

Cells are grouped into work packages of contiguous priority order and assigned to
working days using an assumed daily production rate. This is a simple sequencing
aid, not a vessel-routing optimiser.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_schedule(cut: np.ndarray, priority: np.ndarray, x: np.ndarray, y: np.ndarray, cell_area: float,
                   daily_production_m3: float = 8000.0, min_cut: float = 0.01) -> pd.DataFrame:
    """Return one row per dredged cell, ordered by priority then cut depth, with a day index.

    Parameters
    ----------
    cut : planned cut depth [m] (ny, nx)
    priority : navigational priority weight [-]
    x, y : cell-centre coordinates [m] (1-D arrays of length nx and ny)
    daily_production_m3 : assumed dredger production per working day [m^3/day]
    """
    if daily_production_m3 <= 0:
        raise ValueError("daily production must be positive")
    jj, ii = np.nonzero(cut > min_cut)
    if jj.size == 0:
        return pd.DataFrame(columns=["order", "day", "x_m", "y_m", "cut_m", "volume_m3", "priority",
                                     "cumulative_volume_m3"])
    df = pd.DataFrame({"j": jj, "i": ii, "x_m": x[ii], "y_m": y[jj], "cut_m": cut[jj, ii],
                       "volume_m3": cut[jj, ii] * cell_area, "priority": priority[jj, ii]})
    df["priority_score"] = df["priority"] * df["cut_m"]
    df = df.sort_values(["priority", "cut_m"], ascending=False).reset_index(drop=True)
    df["order"] = np.arange(1, len(df) + 1)
    df["cumulative_volume_m3"] = df["volume_m3"].cumsum()
    df["day"] = (np.floor((df["cumulative_volume_m3"] - 1e-9) / daily_production_m3) + 1).astype(int)
    return df[["order", "day", "j", "i", "x_m", "y_m", "cut_m", "volume_m3", "priority", "priority_score",
               "cumulative_volume_m3"]]
