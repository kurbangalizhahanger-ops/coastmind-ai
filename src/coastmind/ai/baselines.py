"""Baseline predictors. Every ML model must beat these to be useful.

A. Persistence:            dz = 0 (the seabed does not change). Mandatory baseline.
B. Exner extrapolation:    dz = -dt_morph * div(q) / (1 - p), i.e. assume today's transport
                           field stays constant over the horizon. This is a PHYSICS
                           baseline that uses the same inputs as the ML models - a strong,
                           fair competitor, not a straw man.
C. Ridge regression:       linear model on standardised features (simple statistical baseline).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import FEATURES


class BaseModel:
    """Common interface for all CoastMind predictors."""

    name = "base"
    supports_uncertainty = False

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> "BaseModel":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        return self.predict(X), None

    @staticmethod
    def _check(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(FEATURES):
            raise ValueError(f"Expected X with shape (n, {len(FEATURES)}), got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input features contain NaN or inf")
        return X

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "BaseModel":
        return joblib.load(path)


class PersistenceModel(BaseModel):
    name = "persistence"

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._check(X)
        return np.zeros(X.shape[0], dtype=np.float32)


class ExnerExtrapolationModel(BaseModel):
    name = "exner_extrapolation"

    def __init__(self, porosity: float = 0.4):
        if not 0 <= porosity < 1:
            raise ValueError("porosity must be in [0, 1)")
        self.porosity = porosity
        self._i_div = FEATURES.index("div_q")
        self._i_dt = FEATURES.index("dt_morph")

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._check(X)
        return (-X[:, self._i_dt] * X[:, self._i_div] / (1.0 - self.porosity)).astype(np.float32)


class RidgeModel(BaseModel):
    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipeline.fit(self._check(X), np.asarray(y, dtype=np.float32))
        return self

    def predict(self, X):
        return self.pipeline.predict(self._check(X)).astype(np.float32)
