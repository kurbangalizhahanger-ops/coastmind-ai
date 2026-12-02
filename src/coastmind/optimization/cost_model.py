"""HYPOTHETICAL cost model for dredging decisions.

All monetary values are in HCU ("hypothetical cost units"). They are NOT real prices
and must not be read as financial savings. They only allow strategies to be compared
under one consistent, documented set of assumptions:

    C_dredging   = c_unit * V + C_mobilisation * [V > 0]
    C_environment = sum_i  p_env * w_i * V_i       (w_i in [0, 1]: habitat sensitivity weight)
    J            = C_dredging + lambda * C_environment
    Reactive (unplanned) dredging after a depth failure costs c_unit * multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    unit_cost: float = 12.0                 # HCU per m^3
    mobilisation: float = 50_000.0          # HCU per campaign
    reactive_multiplier: float = 1.5        # [-]
    env_lambda: float = 1.0                 # [-]
    env_unit_penalty: float = 20.0          # HCU per m^3 at weight 1
    shortfall_penalty: float = 500.0        # HCU per m^3 of unmet requirement (LP only)

    def __post_init__(self) -> None:
        if min(self.unit_cost, self.mobilisation, self.env_lambda, self.env_unit_penalty) < 0:
            raise ValueError("Cost parameters must be non-negative")
        if self.reactive_multiplier < 1:
            raise ValueError("reactive_multiplier should be >= 1")

    @classmethod
    def from_config(cls, dredging_cfg: dict) -> "CostModel":
        c = dredging_cfg["cost"]
        return cls(unit_cost=float(c["unit_cost_hcu_per_m3"]), mobilisation=float(c["mobilisation_hcu"]),
                   reactive_multiplier=float(c["reactive_unit_cost_multiplier"]),
                   env_lambda=float(c["environmental_lambda"]),
                   env_unit_penalty=float(c["environmental_unit_penalty_hcu_per_m3"]),
                   shortfall_penalty=float(c["shortfall_penalty_hcu_per_m3"]))

    def dredging_cost(self, volume_m3: float, reactive: bool = False) -> float:
        if volume_m3 < 0:
            raise ValueError("volume must be non-negative")
        if volume_m3 == 0:
            return 0.0
        rate = self.unit_cost * (self.reactive_multiplier if reactive else 1.0)
        return rate * volume_m3 + self.mobilisation

    def environmental_cost(self, cut: np.ndarray, env_weight: np.ndarray, cell_area: float) -> float:
        return float(np.sum(cut * cell_area * env_weight) * self.env_unit_penalty)

    def objective(self, cut: np.ndarray, env_weight: np.ndarray, cell_area: float) -> float:
        """J = C_dredging + lambda * C_environment [HCU]."""
        vol = float(cut.sum() * cell_area)
        return self.dredging_cost(vol) + self.env_lambda * self.environmental_cost(cut, env_weight, cell_area)
