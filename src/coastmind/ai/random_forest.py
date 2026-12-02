"""Random Forest regression of seabed change (Breiman, 2001; scikit-learn implementation).

Why a Random Forest: it captures non-linear threshold behaviour (sediment only moves
above a critical stress), needs little feature scaling, is robust to outliers and gives
an ensemble spread (std of the individual trees) that can be used as a rough
uncertainty indicator. That spread is NOT a calibrated probability; its empirical
coverage is measured in evaluation.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from .baselines import BaseModel
from .preprocessing import FEATURES


class RandomForestModel(BaseModel):
    name = "random_forest"
    supports_uncertainty = True

    def __init__(self, n_estimators: int = 200, max_depth: int | None = 18, min_samples_leaf: int = 5,
                 max_features: float | str = 0.5, n_jobs: int = -1, random_state: int = 7, **_: Any):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                           max_features=max_features, n_jobs=n_jobs, random_state=random_state)
        self.model = RandomForestRegressor(**self.params)

    def fit(self, X, y, X_val=None, y_val=None):
        self.model.fit(self._check(X), np.asarray(y, dtype=np.float32))
        return self

    def predict(self, X):
        return self.model.predict(self._check(X)).astype(np.float32)

    def predict_with_uncertainty(self, X, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        """Mean prediction and standard deviation across trees (ensemble spread) [m]."""
        X = self._check(X)
        means = np.empty(X.shape[0], dtype=np.float32)
        stds = np.empty(X.shape[0], dtype=np.float32)
        for start in range(0, X.shape[0], chunk):
            xs = X[start:start + chunk]
            per_tree = np.stack([t.predict(xs) for t in self.model.estimators_])
            means[start:start + chunk] = per_tree.mean(axis=0)
            stds[start:start + chunk] = per_tree.std(axis=0)
        return means, stds

    def feature_importance(self) -> dict[str, float]:
        """Impurity-based importance (biased towards high-cardinality features)."""
        return dict(zip(FEATURES, map(float, self.model.feature_importances_)))

    def permutation_importance(self, X, y, n_repeats: int = 3, max_rows: int = 20_000, seed: int = 0
                               ) -> dict[str, float]:
        """Permutation importance on held-out data (drop in R^2 when a feature is shuffled)."""
        X = self._check(X)
        rng = np.random.default_rng(seed)
        if X.shape[0] > max_rows:
            idx = rng.choice(X.shape[0], max_rows, replace=False)
            X, y = X[idx], np.asarray(y)[idx]
        r = permutation_importance(self.model, X, y, n_repeats=n_repeats, random_state=seed, n_jobs=1)
        return dict(zip(FEATURES, map(float, r.importances_mean)))
