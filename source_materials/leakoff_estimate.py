# -*- coding: utf-8 -*-
"""按 B106 层表估算分层 Carter 滤失系数, 并在现有 134 个缝形上估算滤失量与等缝体积所需时长。

用法:
    python leakoff_estimate.py <资料包根目录> [输出目录]

口径(均为假设, 需用小型压裂测试资料标定):
    C_L = (sigma_h + p_net - p_i) * sqrt(k_h * S / (pi * mu_o))       储层压缩控制, 单面, m/s^0.5
    S   = phi*c_o + (alpha-phi)/K_s + alpha^2/K_v                      与产能模型的储集系数一致
    k_h 取 layer_table_G0.csv 的绝对渗透率 (G1 层表的 kh 已乘油相相对渗透率, 不能用于滤失)
    p_net = 1.5 MPa, mu_o = 1.35 mPa.s, c_o = 0.0015 /MPa, K_s = 40 GPa
滤失量估算: 暴露面积随时间线性增长时, V_L = (8/3) * mean(C_L) * A * sqrt(t)  (双面 Carter)。
"""
import sys, os, json
import numpy as np, pandas as pd

SC = 143.38 / 143.31
MU_O, C_O, K_S, P_NET, Q_INJ, V0 = 1.35e-3, 1.5e-9, 40e9, 1.5e6, 0.02, 1.8


def main(root, outdir):
    R = os.path.join(root, "07_核验与来源", "复算结果"); D = os.path.join(root, "04_数据")
    os.makedirs(outdir, exist_ok=True)
    g = pd.read_csv(os.path.join(R, "geology_layer_gK.csv"))
    g0 = pd.read_csv(os.path.join(D, "geology", "layer_table_G0.csv"))[["K", "kh_mD"]].rename(columns={"kh_mD": "kh_abs_mD"})
    g = g.merge(g0, on="K").sort_values("top_MD_m").reset_index(drop=True)
    k = g.kh_abs_mD.values * 9.869e-16
    phi, a, E, nu = g.por_frac.values, g.biot_alpha.values, g.E_GPa.values * 1e9, g.nu.values
    Kv = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    S = phi * C_O + (a - phi) / K_S + a * a / Kv
    dp = (g.sigma_h_MPa.values - g.p_i_MPa.values) * 1e6 + P_NET
    g["dp_MPa"], g["S_per_MPa"], g["C_L_m_sqrt_s"] = dp / 1e6, S * 1e6, dp * np.sqrt(k * S / (np.pi * MU_O))
    g["h_m"] = g.bot_MD_m - g.top_MD_m
    cols = ["K", "top_MD_m", "bot_MD_m", "ss_class", "kh_abs_mD", "por_frac", "sigma_h_MPa", "p_i_MPa", "dp_MPa", "S_per_MPa", "C_L_m_sqrt_s"]
    g[cols].to_csv(os.path.join(outdir, "B106_layer_carter_estimate.csv"), index=False, encoding="utf-8-sig")
    z = g[g.K >= 41]
    print(z.groupby("ss_class").apply(lambda s: pd.Series({"层厚_m": s.h_m.sum(), "k中位数_mD": s.kh_abs_mD.median(),
          "C_L中位数": s.C_L_m_sqrt_s.median(), "C_L最小": s.C_L_m_sqrt_s.min(), "C_L最大": s.C_L_m_sqrt_s.max()})).to_string(float_format=lambda v: f"{v:.3g}"))

    bot = g.bot_MD_m.values
    rows = []
    for n in range(134):
        cid = f"u{n:03d}"; cd = os.path.join(D, "production134", f"{cid}_s1_actual")
        f = np.load(os.path.join(cd, "fields.npz")); s = json.load(open(os.path.join(cd, "summary.json"), encoding="utf-8"))
        row, perf = f["pl3d_row"], f["perf"]
        md = s["model"]["perf"]["MD_m"] + (row - row[perf].mean()) * 0.5 * SC
        i = np.clip(np.searchsorted(bot, md, side="right"), 0, len(g) - 1)
        cl = g.C_L_m_sqrt_s.values[i]; cls = g.ss_class.values[i]; A = len(row) * 0.5
        b = (8 / 3) * cl.mean() * A
        VL = b * np.sqrt(90.0)
        T_eq = ((b + np.sqrt(b * b + 4 * Q_INJ * V0)) / (2 * Q_INJ)) ** 2      # Q*T = V0 + b*sqrt(T)
        sand = np.isin(cls, ["Ⅰ", "Ⅱ", "Ⅲ"])
        rows.append(dict(case_id=cid, contact_area_m2=A, mean_C_L=cl.mean(), leakoff_90s_m3=VL,
                         efficiency_same_footprint=V0 / (V0 + VL), T_equal_volume_s=T_eq,
                         leakoff_share_class_I_III=(cl * sand).sum() / cl.sum(), area_share_class_I_II=np.isin(cls, ["Ⅰ", "Ⅱ"]).mean()))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(outdir, "leakoff_estimate_134.csv"), index=False, encoding="utf-8-sig")
    m = d.iloc[:106]; q = [0, .1, .25, .5, .75, .9, 1]
    print("106例 现有缝形上90 s滤失量 m3 分位:", m.leakoff_90s_m3.quantile(q).round(2).tolist())
    print("106例 等缝体积所需时长 s 分位:", m.T_equal_volume_s.quantile(q).round(0).tolist())
    print("106例 Ⅰ～Ⅲ类接触承担的滤失份额 中位数: %.2f ; Ⅰ、Ⅱ类接触面积份额 中位数: %.2f" % (m.leakoff_share_class_I_III.median(), m.area_share_class_I_II.median()))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "leakoff_out")
