"""Gradient-boosted trees (XGBoost; Chen & Guestrin, 2016) for seabed change.

Boosting adds shallow trees one at a time, each fitting the residual errors of the
previous ones. Early stopping on the VALIDATION scenarios picks the number of trees,
which limits over-fitting. No uncertainty estimate is produced by this model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .baselines import BaseModel
from .preprocessing import FEATURES

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    XGBOOST_AVAILABLE = False


class XGBoostModel(BaseModel):
    name = "xgboost"

    def __init__(self, n_estimators: int = 800, learning_rate: float = 0.05, max_depth: int = 8,
                 subsample: float = 0.8, colsample_bytree: float = 0.8, min_child_weight: float = 5,
                 early_stopping_rounds: int | None = 50, n_jobs: int = -1, random_state: int = 7, **_: Any):
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is not installed: pip install xgboost")
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                           subsample=subsample, colsample_bytree=colsample_bytree,
                           min_child_weight=min_child_weight, n_jobs=n_jobs, random_state=random_state,
                           tree_method="hist", objective="reg:squarederror")
        self.early_stopping_rounds = early_stopping_rounds
        self.model = xgb.XGBRegressor(**self.params, early_stopping_rounds=early_stopping_rounds)
        self.best_iteration: int | None = None

    def fit(self, X, y, X_val=None, y_val=None):
        X = self._check(X)
        if X_val is not None and y_val is not None and self.early_stopping_rounds:
            self.model.fit(X, y, eval_set=[(self._check(X_val), y_val)], verbose=False)
            self.best_iteration = int(self.model.best_iteration)
        else:
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X, y, verbose=False)
        return self

    def predict(self, X):
        return self.model.predict(self._check(X)).astype(np.float32)

    def feature_importance(self) -> dict[str, float]:
        """Gain-based importance normalised to sum to 1."""
        imp = self.model.feature_importances_
        return dict(zip(FEATURES, map(float, imp)))
