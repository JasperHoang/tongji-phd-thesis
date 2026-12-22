"""网格与模型（半域 y ≥ 0；缝面位于 y = 0，与第一层基质共面耦合）。

x、z：缝足迹外扩 margin 的矩形内沿用 PL3D 网格（1 m × 0.5 m），缝面单元与 PL3D 一一对应；
      矩形以外按 rx、rz 几何放大，外延 L_h、L_v。
y   ：首层 dy1，按 ry 放大到 L_h。
L_h = ext_factor·2√(η_h,max·t_end)；L_v 用 k_v 同理。η 取层表实际层（不含伪层）的最大值。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from case_input import CaseInput, to_MD
from conductivity import FractureMap, build_fracture_map
from config import Config, DAY, MPA
from layer_props import LayerTable, RowProps, row_properties

logger = logging.getLogger(__name__)


def geometric(first: float, r: float, L: float) -> np.ndarray:
    """首格 first、公比 r 的单元尺寸序列，累计长度刚好 ≥ L。"""
    if first <= 0 or r <= 1.0:
        raise ValueError("几何网格需要首格 > 0、公比 > 1")
    sizes, total = [], 0.0
    while total < L:
        sizes.append(first * r ** len(sizes))
        total += sizes[-1]
    return np.array(sizes)


@dataclass(frozen=True)
class Model:
    dx: np.ndarray               # (nx,) m
    dy: np.ndarray               # (ny,)
    dz: np.ndarray               # (nz,)
    kh: np.ndarray               # (nz, nx) m²
    kv: np.ndarray
    S: np.ndarray                # (nz, nx) Pa⁻¹（比储集）
    gxi: np.ndarray              # (nz, nx) γ_k·ξ，Pa⁻¹
    frac_k: np.ndarray           # (nf,) 缝面单元所在网格行
    frac_i: np.ndarray           # (nf,) 网格列
    fmap: FractureMap
    sig0: np.ndarray             # (nf,) 初始闭合应力 σ_h − p_i，Pa
    perf: np.ndarray             # (nf,) 射孔单元（D = Δp）
    mu: float                    # Pa·s
    c_f: float                   # 缝内流体压缩系数 Pa⁻¹
    coupling: bool = True
    matrix_stress_dependence: bool = True
    fracture_stress_dependence: bool = True


@dataclass(frozen=True)
class Built:
    model: Model
    rows: RowProps
    md_top: np.ndarray           # (nz,) 网格行顶、底的近似测深
    md_bot: np.ndarray
    meta: dict
    warnings: tuple


def extension(tab: LayerTable, cfg: Config) -> tuple[float, float, float, float]:
    real = ~tab.pseudo
    mu, t = cfg.fluid.mu_mPa_s * 1e-3, cfg.schedule.days * DAY
    eta_h = float(np.max(tab.kh[real] / (mu * tab.S[real])))
    eta_v = float(np.max(tab.kv[real] / (mu * tab.S[real])))
    f = 2.0 * cfg.grid.ext_factor
    return f * np.sqrt(eta_h * t), f * np.sqrt(eta_v * t), eta_h, eta_v


def build_model(case: CaseInput, tab: LayerTable, cfg: Config) -> Built:
    g = cfg.grid
    hx, hu = float(case.x[1] - case.x[0]), float(case.u[1] - case.u[0])
    rows = np.nonzero(case.fracture.any(1))[0]
    cols = np.nonzero(case.fracture.any(0))[0]
    mz, mx = int(np.ceil(g.margin_z_m / hu)), int(np.ceil(g.margin_x_m / hx))
    r0, r1 = max(int(rows[0]) - mz, 0), min(int(rows[-1]) + mz, case.u.size - 1)
    c0, c1 = max(int(cols[0]) - mx, 0), min(int(cols[-1]) + mx, case.x.size - 1)
    L_h, L_v, eta_h, eta_v = extension(tab, cfg)
    gx, gz = geometric(hx * g.rx, g.rx, L_h), geometric(hu * g.rz, g.rz, L_v)
    dx = np.concatenate([gx[::-1], np.full(c1 - c0 + 1, hx), gx])
    dz = np.concatenate([gz[::-1], np.full(r1 - r0 + 1, hu), gz])
    dy = geometric(g.dy1_m, g.ry, L_h)
    ix0, kz0 = gx.size - c0, gz.size - r0            # 网格列 = PL3D 列 + ix0；网格行 = PL3D 行 + kz0
    u_edges = (case.u[r0] - 0.5 * hu - gz.sum()) + np.concatenate([[0.0], np.cumsum(dz)])
    md_top, md_bot = to_MD(u_edges[:-1]), to_MD(u_edges[1:])
    rp = row_properties(tab, md_top, md_bot)
    tile = lambda a: np.repeat(a[:, None], dx.size, axis=1)

    fk, fi = np.nonzero(case.fracture)
    sig0 = case.sigma_h[fk, fi] - tab.dpi_dMD * to_MD(case.u[fk])
    if np.any(sig0 <= 0):
        raise ValueError(f"{case.case_id}：{int((sig0 <= 0).sum())} 个缝面单元 σ_h ≤ p_i，闭合应力非正")
    jc = int(np.argmin(np.abs(case.x - case.source_x)))
    ks = int(np.argmin(np.abs(case.u - case.source_u)))
    if not case.fracture[ks, jc]:
        raise ValueError(f"{case.case_id}：射孔所在单元不是缝面单元")
    perf = (fi == jc) & (np.abs(case.u[fk] - case.source_u) <= g.perf_half_m + 1e-9)
    fmap, fmeta = build_fracture_map(case.w_p[fk, fi], case.d_p_m, sig0, cfg)
    # 缝面孤岛（4 邻接）：与射孔不连通的缝面只经基质间接供油；15/134 例有 2–6 块。保留在模型中，单独报告面积
    lab, n_isl = ndimage.label(case.fracture)
    conn_area = float((lab == lab[ks, jc]).sum() * hx * hu)
    model = Model(dx, dy, dz, tile(rp.kh), tile(rp.kv), tile(rp.S), tile(rp.gxi), fk + kz0, fi + ix0, fmap,
                  sig0, perf, cfg.fluid.mu_mPa_s * 1e-3, cfg.fluid.c_o_per_MPa / MPA, cfg.coupling,
                  cfg.matrix_stress_dependence, cfg.fracture_stress_dependence)

    md_perf = float(to_MD(case.source_u))
    p_i_perf = tab.dpi_dMD * md_perf
    p_wf = p_i_perf - cfg.schedule.dp_MPa * MPA
    beyond = float(rp.w_thick[fk + kz0][:, tab.pseudo].sum(1).mean())
    meta = {"grid": {"nx": int(dx.size), "ny": int(dy.size), "nz": int(dz.size),
                     "n_matrix": int(dx.size * dy.size * dz.size), "n_frac": int(fk.size),
                     "core_cols_pl3d": [c0, c1], "core_rows_pl3d": [r0, r1], "L_h_m": L_h, "L_v_m": L_v,
                     "eta_h_max_m2_s": eta_h, "eta_v_max_m2_s": eta_v,
                     "domain_m": {"x": float(dx.sum()), "y": float(dy.sum()), "z": float(dz.sum())},
                     "MD_range_m": [float(md_top[0]), float(md_bot[-1])], "ix0": int(ix0), "kz0": int(kz0)},
            "fracture_area_m2": float(fk.size * hx * hu),
            "fracture_area_connected_m2": conn_area, "n_islands": int(n_isl),
            "frac_MD_range_m": [float(to_MD(case.u[rows[0]] - hu / 2)), float(to_MD(case.u[rows[-1]] + hu / 2))],
            "perf": {"cells": int(perf.sum()), "MD_m": md_perf, "zone": fmap.zone[perf].tolist(),
                     "p_i_MPa": p_i_perf / MPA, "p_wf_MPa": p_wf / MPA},
            "sig0_MPa": {"min": float(sig0.min() / MPA), "p50": float(np.median(sig0) / MPA),
                         "max": float(sig0.max() / MPA)},
            "frac_area_share_beyond_table": beyond, "conductivity": fmeta}
    warns = []
    if p_wf < cfg.fluid.p_b_MPa * MPA:
        warns.append(f"p_wf = {p_wf / MPA:.2f} MPa 低于饱和压力 {cfg.fluid.p_b_MPa} MPa：单相假设不成立")
    if beyond > 0:
        warns.append(f"缝面 {100 * beyond:.1f}% 落在层表（K1–K135）以外，按 {cfg.beyond_table} 外推")
    if n_isl > 1:
        warns.append(f"缝面有 {n_isl} 块孤岛，与射孔连通的只有 {conn_area:.0f} / {fk.size * hx * hu:.0f} m²")
    return Built(model, rp, md_top, md_bot, meta, tuple(warns))
