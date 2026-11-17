"""闭合后导流能力图：由支撑缝宽 w_p 分三区，C 随闭合应力 σ'_c = σ_h − p_f 指数衰减。

  有效支撑区 w_p ≥ n_d·d_p ：C = max(C_p, C_u)，C_p = C0·e^{-βp σ'}·w_p/w_lab
  部分单层区 trace·d_p ≤ w_p < n_d·d_p：linear 同上；unpropped 取 C_u；monolayer 取 w_p = n_d·d_p 的 C_p
  无支撑区   w_p < trace·d_p ：C = C_u = Cu0·e^{-βu σ'}
w_lab = 实验铺砂浓度 /（ρ_s·φ_m）为实验充填层厚度。取 max 保证有砂处不低于无支撑缝。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import Config, MPA, UM2CM_TO_M3

ZONE_NAMES = ("无支撑", "部分单层", "有效支撑")


@dataclass(frozen=True)
class FractureMap:
    zone: np.ndarray             # (nf,) 0/1/2
    A_p: np.ndarray              # (nf,) C_p 在 σ'=0 的值，m³；0 表示该格不用支撑剂分支
    A_u: float                   # C_u 在 σ'=0 的值，m³
    beta_p: float                # Pa⁻¹
    beta_u: float
    C_const: Optional[float]     # 非 None 时 C 恒为该值（infinite 模式、解析验证）
    w_pore_half: np.ndarray      # (nf,) 半域缝内孔隙宽度 m，只用于缝内储集

    def C(self, sig_eff: np.ndarray) -> np.ndarray:
        """导流能力 m³（= k_f·w）。"""
        if self.C_const is not None:
            return np.full(np.shape(sig_eff), float(self.C_const))
        return np.maximum(self.A_p * np.exp(-self.beta_p * sig_eff), self.A_u * np.exp(-self.beta_u * sig_eff))


def constant_map(nf: int, C: float, w_pore_half: float = 0.0) -> FractureMap:
    """导流能力处处为常数的缝面（解析解验证用）。"""
    return FractureMap(np.full(nf, 2, int), np.zeros(nf), 0.0, 0.0, 0.0, float(C), np.full(nf, w_pore_half))


def build_fracture_map(w_p: np.ndarray, d_p: float, sig0: np.ndarray, cfg: Config) -> tuple[FractureMap, dict]:
    fr = cfg.fracture
    if d_p <= 0 or np.any(w_p < 0):
        raise ValueError("粒径须为正，支撑缝宽不能为负")
    w_lab = fr.lab_conc_kg_m2 / (fr.rho_s_kg_m3 * fr.phi_m)
    zone = np.where(w_p >= fr.n_d * d_p, 2, np.where(w_p >= fr.trace_frac * d_p, 1, 0))
    w_eff = np.where(zone == 2, w_p, 0.0)
    if fr.partial == "linear":
        w_eff = np.where(zone == 1, w_p, w_eff)
    elif fr.partial == "monolayer":
        w_eff = np.where(zone == 1, fr.n_d * d_p, w_eff)
    C0 = fr.C0_um2cm * UM2CM_TO_M3
    A_u = fr.Cu0_um2cm * UM2CM_TO_M3
    A_p = C0 * w_eff / w_lab
    C_inf = fr.C_inf_um2cm * UM2CM_TO_M3 if cfg.mode == "infinite" else None
    w_h = (12.0 * A_u * np.exp(-fr.beta_u_per_MPa / MPA * sig0)) ** (1.0 / 3.0)   # 无支撑缝立方定律水力缝宽
    w_pore = np.maximum(w_p * fr.phi_f_pack, w_h)
    fmap = FractureMap(zone, A_p, A_u, fr.beta_p_per_MPa / MPA, fr.beta_u_per_MPa / MPA, C_inf, 0.5 * w_pore)
    C_init = fmap.C(sig0)
    meta = {"w_lab_mm": w_lab * 1e3, "d_p_mm": d_p * 1e3,
            "zone_cells": {ZONE_NAMES[z]: int((zone == z).sum()) for z in range(3)},
            "C_init_um2cm": {q: float(np.quantile(C_init, p) / UM2CM_TO_M3)
                             for q, p in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("max", 1.0))}}
    return fmap, meta
