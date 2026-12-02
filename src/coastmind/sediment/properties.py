"""Non-cohesive sediment properties and derived quantities (Soulsby, 1997).

Symbols
-------
d50   median grain diameter [m]
s     relative density rho_s / rho_w [-]
D*    dimensionless grain size  D* = [g (s-1) / nu^2]^(1/3) d50   [-]
theta_cr  critical Shields parameter (Soulsby & Whitehouse, 1997):
          theta_cr = 0.30 / (1 + 1.2 D*) + 0.055 [1 - exp(-0.020 D*)]
w_s   settling velocity (Soulsby, 1997):
          w_s = nu / d50 * ( sqrt(10.36^2 + 1.049 D*^3) - 10.36 )   [m/s]
tau_cr = theta_cr * g (rho_s - rho_w) d50   [Pa]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SedimentProperties:
    d50: float = 2.0e-4          # [m]
    d90: float = 4.0e-4          # [m]
    rho_s: float = 2650.0        # [kg/m^3]
    rho_w: float = 1025.0        # [kg/m^3]
    porosity: float = 0.4        # [-]
    nu: float = 1.36e-6          # kinematic viscosity [m^2/s]
    g: float = 9.81              # [m/s^2]
    theta_cr_factor: float = 1.0 # sensitivity multiplier on theta_cr [-]

    def __post_init__(self) -> None:
        if not 0 < self.d50 < 0.1:
            raise ValueError(f"d50 = {self.d50} m is outside a plausible range (0, 0.1) m")
        if self.d90 < self.d50:
            raise ValueError("d90 must be >= d50")
        if self.rho_s <= self.rho_w:
            raise ValueError("Sediment must be denser than water")
        if not 0 <= self.porosity < 1:
            raise ValueError("Porosity must be in [0, 1)")
        if self.theta_cr_factor <= 0:
            raise ValueError("theta_cr_factor must be positive")

    @property
    def s(self) -> float:
        """Relative density [-]."""
        return self.rho_s / self.rho_w

    @property
    def d_star(self) -> float:
        """Dimensionless grain size D* [-]."""
        return (self.g * (self.s - 1.0) / self.nu ** 2) ** (1.0 / 3.0) * self.d50

    @property
    def theta_cr(self) -> float:
        """Critical Shields parameter (Soulsby & Whitehouse 1997) x sensitivity factor [-]."""
        ds = self.d_star
        base = 0.30 / (1.0 + 1.2 * ds) + 0.055 * (1.0 - np.exp(-0.020 * ds))
        return float(base * self.theta_cr_factor)

    @property
    def tau_cr(self) -> float:
        """Critical bed shear stress for initiation of motion [Pa]."""
        return self.theta_cr * self.g * (self.rho_s - self.rho_w) * self.d50

    @property
    def settling_velocity(self) -> float:
        """Settling velocity w_s [m/s] (Soulsby 1997)."""
        ds = self.d_star
        return float(self.nu / self.d50 * (np.sqrt(10.36 ** 2 + 1.049 * ds ** 3) - 10.36))

    @property
    def z0_grain(self) -> float:
        """Grain-related (skin) roughness length z0 = ks/30, ks = 2.5 d50 [m]."""
        return 2.5 * self.d50 / 30.0

    def shields(self, tau: np.ndarray) -> np.ndarray:
        """Shields parameter theta = tau / (g (rho_s - rho_w) d50) [-]."""
        return np.asarray(tau) / (self.g * (self.rho_s - self.rho_w) * self.d50)

    @classmethod
    def from_config(cls, sediment_cfg: dict, physics_cfg: dict, d50: float | None = None,
                    theta_cr_factor: float | None = None) -> "SedimentProperties":
        sc = sediment_cfg["sediment"]
        c = physics_cfg["constants"]
        d = float(sc["d50_m"] if d50 is None else d50)
        tcf = float(sediment_cfg["transport"].get("theta_cr_factor", 1.0) if theta_cr_factor is None
                    else theta_cr_factor)
        return cls(d50=d, d90=d * float(sc["d90_over_d50"]), rho_s=float(sc["rho_sediment"]),
                   rho_w=float(c["rho_water"]), porosity=float(sc["porosity"]), nu=float(c["nu_water"]),
                   g=float(c["g"]), theta_cr_factor=tcf)
