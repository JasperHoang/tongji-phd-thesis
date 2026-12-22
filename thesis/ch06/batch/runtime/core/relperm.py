"""relperm.py - oil/water relative permeability + fractional flow (two-phase IMPES).

Heshui Chang 7 shale oil model defaults (user-supplied):
    S_wc = 0.37   (irreducible water saturation)
    S_or = 0.50   (residual oil saturation)
    k_ro(S_w) = 18.28 * (1 - S_w - S_or)^2     (oil rel-perm)
    k_rw(S_w) = 7.13  * (S_w - S_wc)^2         (water rel-perm)
    mu_o = 1.5e-3 Pa.s
    mu_w = 0.5e-3 Pa.s

End-point clamping:
    S_w <= S_wc       -> k_rw = 0, k_ro = k_ro(S_wc)   (only oil flows)
    S_w >= 1 - S_or   -> k_ro = 0, k_rw = k_rw(1-S_or) (only water flows)

The clamp is done on a CLIPPED copy of S_w so that the formulas never produce
negative or non-monotonic values when callers feed transient overshoots
(e.g. inside Newton iterations or right after explicit IMPES updates).

Public API (all functions are vectorised and accept (n,) numpy arrays):
    krw(Sw, p)
    kro(Sw, p)
    fw(Sw, p)            -> water fractional flow, in [0, 1]
    lambda_t(Sw, p)      -> total mobility = krw/mu_w + kro/mu_o, in [1/(Pa.s)]
    dfw_dSw(Sw, p)       -> derivative of fw, used for CFL bound
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np


@dataclass
class RelPermParams:
    """Saturation-function parameters. Defaults = Heshui Chang 7 case."""
    S_wc: float = 0.37
    S_or: float = 0.50
    a_o: float = 18.28      # leading coefficient for k_ro
    a_w: float = 7.13       # leading coefficient for k_rw
    n_o: float = 2.0        # Corey-style exponent for oil
    n_w: float = 2.0        # Corey-style exponent for water
    mu_o: float = 1.5e-3    # Pa.s
    mu_w: float = 0.5e-3    # Pa.s
    rho_o: float = 850.0    # kg/m^3   (re-uses v4 single-phase rho)
    rho_w: float = 1000.0   # kg/m^3
    c_o: float = 5.0e-10    # 1/Pa
    c_w: float = 4.4e-10    # 1/Pa

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Fluid and relative-permeability inputs must be finite")
        if min(self.mu_o, self.mu_w, self.rho_o, self.rho_w, self.n_o, self.n_w) <= 0:
            raise ValueError("Viscosities, densities and exponents must be positive")
        if min(self.c_o, self.c_w, self.a_o, self.a_w) < 0 or self.a_o+self.a_w == 0:
            raise ValueError("Invalid compressibility or relative permeability coefficients")
        if not (0.0 <= self.S_wc < 1.0 - self.S_or <= 1.0):
            raise ValueError(
                f"endpoint inconsistency: S_wc={self.S_wc}, "
                f"1-S_or={1-self.S_or}; need S_wc < 1-S_or"
            )

    @property
    def Sw_max(self) -> float:
        return 1.0 - self.S_or


def _clip_Sw(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    """Clamp S_w to [S_wc, 1-S_or] for rel-perm evaluation. Does NOT modify
    the caller's array; returns a copy so the original transient state is
    preserved (important for IMPES diagnostics)."""
    return np.clip(Sw, p.S_wc, p.Sw_max)


def krw(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    Sw_c = _clip_Sw(Sw, p)
    return p.a_w * (Sw_c - p.S_wc) ** p.n_w


def kro(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    Sw_c = _clip_Sw(Sw, p)
    return p.a_o * (1.0 - Sw_c - p.S_or) ** p.n_o


def lambda_w(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    return krw(Sw, p) / p.mu_w


def lambda_o(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    return kro(Sw, p) / p.mu_o


def lambda_t(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    return lambda_w(Sw, p) + lambda_o(Sw, p)


def fw(Sw: np.ndarray, p: RelPermParams) -> np.ndarray:
    """Water fractional flow. fw = lambda_w / lambda_t. Defined and in [0, 1]
    everywhere; at S_w <= S_wc -> fw = 0, at S_w >= 1-S_or -> fw = 1."""
    lw = lambda_w(Sw, p)
    lo = lambda_o(Sw, p)
    lt = lw + lo
    out = np.zeros_like(np.asarray(Sw, dtype=np.float64))
    nz = lt > 0
    out[nz] = lw[nz] / lt[nz]
    return out


def dfw_dSw(Sw: np.ndarray, p: RelPermParams,
            eps: float = 1.0e-4) -> np.ndarray:
    """Numerical derivative of fw via centred difference (sufficient for CFL
    estimation; we do not differentiate fw in the residual)."""
    return (fw(Sw + eps, p) - fw(Sw - eps, p)) / (2.0 * eps)


def cfl_dt_bound(Sw: np.ndarray, q_t: np.ndarray, V_K: np.ndarray,
                 phi: float, p: RelPermParams) -> float:
    """Conservative CFL bound: dt <= phi * V_K / max(|fw'| * |q_t|).

    q_t is the *signed* total flux out of each cell (m^3/s). Returns +inf
    when nothing is flowing (caller must handle)."""
    speed = np.abs(dfw_dSw(Sw, p)) * np.abs(q_t)
    s_max = float(np.max(speed))
    if s_max <= 0.0:
        return np.inf
    return float(np.min(phi * V_K) / s_max)
