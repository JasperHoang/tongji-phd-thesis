"""产量换算与逐层归属：缝到了哪里（接触面积）、砂到了哪里（支撑面积）、油从哪里来（交换量、亏空量）。

半域地下量 ×2 为全井，再 ÷B_o 为地面量。
逐层交换量：缝面单元累计交换量按其网格行内各层 k_h·厚度权重分配；
逐层亏空量：基质 Σ S·V·D 按网格行内各层 S·厚度权重分配。两者总量都应等于全程缝—基质交换。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config, DAY
from conductivity import ZONE_NAMES
from layer_props import LayerTable
from model import Built
from simulate import Result
from system import System


def production(res: Result, cfg: Config) -> tuple[pd.DataFrame, dict]:
    Bo = cfg.fluid.B_o
    q_sc = 2.0 * res.q_half / Bo * DAY                       # m³/d（地面）
    ts = pd.DataFrame({"t_day": res.t / DAY, "dt_s": res.dt, "q_res_m3d": 2.0 * res.q_half * DAY,
                       "q_sc_m3d": q_sc, "q_sc_t_d": q_sc * cfg.fluid.rho_sc_kg_m3 / 1e3,
                       "Np_sc_m3": 2.0 * res.V_half / Bo, "J_m3d_MPa": q_sc / cfg.schedule.dp_MPa,
                       "picard_iters": res.iters, "coeff_change": res.coeff_err, "lin_residual": res.lin_res,
                       "dt_cuts": res.cuts})
    rep = {}
    days = sorted({d for d in cfg.schedule.report_days if 0 < d <= cfg.schedule.days} | {cfg.schedule.days})
    for d in days:
        i = int(np.argmin(np.abs(ts["t_day"].to_numpy() - d)))
        if abs(ts["t_day"].iat[i] - d) > 1e-6:
            raise RuntimeError(f"时间步未落在报告时刻 {d} d")
        rep[f"{d:g}d"] = {"Np_sc_m3": float(ts["Np_sc_m3"].iat[i]), "Np_t": float(ts["Np_sc_m3"].iat[i]
                          * cfg.fluid.rho_sc_kg_m3 / 1e3), "q_sc_m3d": float(ts["q_sc_m3d"].iat[i])}
    return ts, rep


def layers(b: Built, s: System, res: Result, tab: LayerTable, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    m, rp = b.model, b.rows
    Bo = cfg.fluid.B_o
    wt = rp.w_thick[m.frac_k]                                # (nf, nlayer)
    area = s.area_f
    zone = m.fmap.zone
    inflow = (rp.w_kh[m.frac_k] * res.Qfm[:, None]).sum(0)
    nz, ny, nx = m.dz.size, m.dy.size, m.dx.size
    row_dep = (s.store[:s.Nm] * res.D[:s.Nm]).reshape(nz, ny, nx).sum((1, 2))
    depl = (rp.w_S * row_dep[:, None]).sum(0)
    # 层表外的复制层按所复制端层的类别计入分类统计（u107 起 27 例缝面伸到 1961.4 m 以下，复制 K135 = C73底部）；
    # 是否为复制层另见 checks 中的 *_beyond_table
    cls = tab.cls.astype(str)
    lab = np.where(tab.pseudo, np.char.add(cls, "（层表外复制）"), cls)
    sub = np.where(tab.pseudo, "层表外", tab.sub.astype(str))
    df = pd.DataFrame({"K": tab.K, "top_MD_m": tab.top, "bot_MD_m": tab.bot, "class": lab, "sub_member": sub,
                       "contact_m2": (wt * area[:, None]).sum(0),
                       **{f"{ZONE_NAMES[z]}_m2": (wt * (area * (zone == z))[:, None]).sum(0) for z in range(3)},
                       "inflow_sc_m3": 2.0 * inflow / Bo, "depletion_sc_m3": 2.0 * depl / Bo})
    tot_in, tot_dep = df["inflow_sc_m3"].sum(), df["depletion_sc_m3"].sum()
    df["inflow_share"] = df["inflow_sc_m3"] / tot_in
    df["depletion_share"] = df["depletion_sc_m3"] / tot_dep
    df.loc[tab.pseudo, ["top_MD_m", "bot_MD_m"]] = np.nan
    keep = (df["contact_m2"] > 0) | (df["depletion_share"] > 1e-6)
    by = (df.groupby(["sub_member", "class"], sort=False)
            [["contact_m2", *[f"{ZONE_NAMES[z]}_m2" for z in range(3)], "inflow_sc_m3", "depletion_sc_m3",
              "inflow_share", "depletion_share"]].sum().reset_index())
    by["class_base"] = by["class"].str.replace("（层表外复制）", "", regex=False)   # 按类别汇总时用这一列
    Qfm_sc = 2.0 * res.Qfm.sum() / Bo
    D3 = res.D[:s.Nm].reshape(nz, ny, nx)
    bnd = max(float(D3[:, :, 0].max()), float(D3[:, :, -1].max()), float(D3[:, -1, :].max()),
              float(D3[0].max()), float(D3[-1].max())) / s.dp
    checks = {"inflow_vs_Qfm": abs(tot_in - Qfm_sc) / Qfm_sc, "depletion_vs_Qfm": abs(tot_dep - Qfm_sc) / Qfm_sc,
              "contact_vs_area": abs(df["contact_m2"].sum() - area.sum()) / area.sum(),
              "boundary_D_over_dp": bnd,
              "depletion_share_beyond_table": float(df.loc[tab.pseudo, "depletion_share"].sum()),
              "inflow_share_beyond_table": float(df.loc[tab.pseudo, "inflow_share"].sum())}
    return df[keep].reset_index(drop=True), by, checks


def warnings_from(checks: dict, res: Result) -> list[str]:
    w = []
    if checks["boundary_D_over_dp"] > 0.05:           # 一维估计：ext_factor=1.5 时最坏层 3.4%
        w.append(f"外边界压降达 Δp 的 {100 * checks['boundary_D_over_dp']:.1f}%：计算域偏小，增大 grid.ext_factor")
    if res.mass_err > 1e-6 or res.fm_err > 1e-6:      # 舍入下限约 1e-7（见 test_analytic V1b）
        w.append(f"质量守恒误差偏大：井 {res.mass_err:.1e}，缝—基质 {res.fm_err:.1e}")
    if np.max(res.lin_res) > 1e-8:
        w.append(f"线性求解相对残差最大 {np.max(res.lin_res):.1e}")
    if checks["depletion_share_beyond_table"] > 0.05:
        w.append(f"{100 * checks['depletion_share_beyond_table']:.1f}% 的产量来自层表外复制层")
    return w
