"""Physics-informed hybrid models: machine learning of the Exner-extrapolation residual.

    dz_pred = dz_exner + f_ML(X),      dz_exner = -dt_morph * div(q) / (1 - p)

The physics term carries the first-order behaviour (today's transport divergence held
constant); the ML model only learns the correction, i.e. how the bed evolution departs
from that linear extrapolation over the horizon (feedback of bed change on the flow,
changing forcing, non-linear transport). Motivation: in the first experiments the pure
physics extrapolation outperformed the pure ML models, so a residual formulation is the
natural way to let ML add value without discarding the physics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .baselines import BaseModel, ExnerExtrapolationModel
from .random_forest import RandomForestModel
from .xgboost_model import XGBOOST_AVAILABLE, XGBoostModel


class HybridResidualModel(BaseModel):
    """Exner extrapolation + ML residual correction."""

    def __init__(self, learner: BaseModel, porosity: float = 0.4, name: str = "hybrid"):
        self.physics = ExnerExtrapolationModel(porosity)
        self.learner = learner
        self.name = name
        self.supports_uncertainty = getattr(learner, "supports_uncertainty", False)

    def fit(self, X, y, X_val=None, y_val=None):
        X = self._check(X)
        r = np.asarray(y, dtype=np.float32) - self.physics.predict(X)
        r_val = None
        if X_val is not None and y_val is not None:
            r_val = np.asarray(y_val, dtype=np.float32) - self.physics.predict(X_val)
        self.learner.fit(X, r, X_val, r_val)
        return self

    def predict(self, X):
        X = self._check(X)
        return (self.physics.predict(X) + self.learner.predict(X)).astype(np.float32)

    def predict_with_uncertainty(self, X):
        X = self._check(X)
        base = self.physics.predict(X)
        mean, std = self.learner.predict_with_uncertainty(X)
        return (base + mean).astype(np.float32), std


def hybrid_random_forest(params: dict[str, Any], porosity: float, seed: int) -> HybridResidualModel:
    return HybridResidualModel(RandomForestModel(**params, random_state=seed), porosity, "hybrid_random_forest")


def hybrid_xgboost(params: dict[str, Any], porosity: float, seed: int) -> HybridResidualModel:
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost not installed")
    return HybridResidualModel(XGBoostModel(**params, random_state=seed), porosity, "hybrid_xgboost")
