# -*- coding: utf-8 -*-
"""导流折减的接触产能势 P_C —— 由资料包内已有文件直接计算与检验。

用法:
    python pc_index.py <资料包根目录> [输出目录]
    例: python pc_index.py "B106_第三章_双甜点匹配研究资料包_20261110" out

思路(不拟合任何实际产量):
    缝面上求解  div(C grad d) = mu_o * beta_K * d ,  射孔单元 d = 1
        C      单元初始导流能力 (fields.npz 的 C0_um2cm, 1 um2.cm = 1e-14 m3)
        beta_K = g_K * B_o / (T * dp_w)   第K层单位缝面、单位压降的30 d平均吸液速率
        g_K    标准缝分层供液能力 (geology_layer_gK.csv 或情景对应的 geo_profile.csv)
    P_C = sum_i dA_i * g_K(i) * d_i
    现用的 P_p 是其特例: 有效支撑单元 d=1, 其余 d=0。

依赖: numpy, scipy, pandas。只读取资料包, 不启动压裂或产能求解。
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

SC = 143.38 / 143.31          # 相对深度 -> 近似测深的比例 (论文式 2.1 / 3.2)
MU_O, B_O = 1.35e-3, 1.28     # 产能模型: 油黏度 Pa.s, 体积系数
T_PROD, DP_W = 30 * 86400.0, 3.0e6   # 30 d, 井底压降 3 MPa
DX, DY = 1.0, 0.5             # 缝面网格 m
DA = DX * DY


def layer_average(tab, vals):
    """返回函数 f(MD): 0.5 m 高单元与各层重叠厚度加权的层值; 层表外取端层值。"""
    tab = tab.reset_index(drop=True)
    top, bot = tab.top_MD_m.values, tab.bot_MD_m.values
    def f(md_c):
        t, b = md_c - 0.25 * SC, md_c + 0.25 * SC
        ov = np.clip(np.minimum(b, bot) - np.maximum(t, top), 0, None)
        v, s, h = (ov * vals).sum(), ov.sum(), b - t
        if s < h - 1e-9:
            v += (h - s) * (vals[0] if md_c < top[0] else vals[-1])
        return v / h
    return f


def profile_interp(profile_csv):
    """情景对照用: 直接对标准缝扫描剖面 g(MD) 线性插值。"""
    gp = pd.read_csv(profile_csv).sort_values("MD_m")
    return lambda md: float(np.interp(md, gp.MD_m.values, gp.g_end_m3_per_m2.values))


def compute_indices(case_dir, g_of_md, scale=1.0, cond_field="C0_um2cm"):
    """对一个产能算例目录(含 fields.npz, summary.json)计算 P_p, P_C 等。"""
    f = np.load(os.path.join(case_dir, "fields.npz"))
    s = json.load(open(os.path.join(case_dir, "summary.json"), encoding="utf-8"))
    row, col, perf, zone = f["pl3d_row"], f["pl3d_col"], f["perf"], f["zone"]
    C = f[cond_field] * 1e-14
    # pl3d_row 自上而下计数; 射孔三格的中心行对应注入测深
    md = s["model"]["perf"]["MD_m"] + (row - row[perf].mean()) * DY * SC
    g = np.array([g_of_md(m) for m in md])
    n = len(row)
    idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(row, col))}
    I, J, V = [], [], []
    for i, (a, b) in enumerate(zip(row, col)):
        for da, db, fac in ((0, 1, DY / DX), (1, 0, DX / DY)):   # 右邻、下邻
            j = idx.get((int(a) + da, int(b) + db))
            if j is None:
                continue
            ch = 2 * C[i] * C[j] / (C[i] + C[j]) if (C[i] + C[j]) > 0 else 0.0   # 调和平均
            t = ch * fac
            I += [i, j, i, j]; J += [j, i, i, j]; V += [-t, -t, t, t]
    sink = MU_O * scale * g * B_O / (T_PROD * DP_W) * DA
    A = coo_matrix((V, (I, J)), shape=(n, n)).tocsr() + csr_matrix((sink, (range(n), range(n))), shape=(n, n))
    free = ~perf
    d = np.ones(n)
    d[free] = spsolve(A[free][:, free].tocsc(), -A[free][:, perf] @ np.ones(perf.sum()))
    d = np.clip(d, 0.0, 1.0)
    out = dict(P_p=(DA * g * (zone == 2)).sum(), P_all=(DA * g).sum(), P_C=(DA * g * d).sum(),
               A_reach_m2=(DA * d).sum(), Np_30d_m3=s["report"]["30d"]["Np_sc_m3"])
    for k, name in ((2, "propped"), (1, "partial"), (0, "unpropped")):
        m = zone == k
        out[f"d_mean_{name}"] = float(d[m].mean()) if m.any() else np.nan
    if "D_frac_Pa" in f.files:      # 参照: 产能模拟输出的真实缝内压降(30 d)
        out["P_D30_oracle"] = (DA * g * f["D_frac_Pa"][-1] / DP_W).sum()
    return out


def evaluate(df, col, y="Np_30d_m3", k=10):
    rho = spearmanr(df[col], df[y]).statistic
    sel = df.sort_values([col, "case_id"], ascending=[False, True]).head(k)
    act = df.sort_values([y, "case_id"], ascending=[False, True]).head(k)
    return rho, len(set(sel.case_id) & set(act.case_id)), (1 - sel[y].mean() / act[y].mean()) * 100


def main(root, outdir):
    R = os.path.join(root, "07_核验与来源", "复算结果")
    D = os.path.join(root, "04_数据")
    os.makedirs(outdir, exist_ok=True)
    G1 = pd.read_csv(os.path.join(R, "geology_layer_gK.csv")).sort_values("top_MD_m")
    g_layer = layer_average(G1, G1.g_K.values)
    full = pd.read_csv(os.path.join(R, "full134_matching.csv"))

    # 1) 134 个注入位置
    rows = []
    for cid in full.case_id:
        r = compute_indices(os.path.join(D, "production134", f"{cid}_s1_actual"), g_layer)
        r["case_id"] = cid
        rows.append(r)
    df = pd.DataFrame(rows).merge(full[["case_id", "inj_MD_m", "A_p_m2", "R_GS", "P_A_p", "pressure_flag"]], on="case_id")
    df["num"] = df.case_id.str[1:].astype(int)
    df.to_csv(os.path.join(outdir, "pc_index_134.csv"), index=False, encoding="utf-8-sig")
    print("P_p 与资料包 P_A_p 的最大相对偏差: %.2e" % (df.P_p / df.P_A_p - 1).abs().max())
    sets = {"主样本106": df[df.num <= 105], "全批次134": df, "无底部接触85": df[df.num <= 84],
            "无压力标记63": df[(df.num <= 105) & (~df.pressure_flag.astype(bool))]}
    for name, s in sets.items():
        print(f"== {name} (n={len(s)})  秩相关 / 前10命中 / 所选均产与最优差距")
        for col, lab in (("A_p_m2", "有效支撑面积"), ("P_p", "P_p"), ("R_GS", "静态Ⅰ、Ⅱ类接触率"),
                         ("P_C", "P_C"), ("P_D30_oracle", "参照:真实压降加权")):
            rho, hit, reg = evaluate(s, col)
            print(f"   {lab:14s} {rho:+.3f}  {hit:2d}  {reg:5.2f}%")

    # 2) 地质重排/均值化 与 应力缩放 两组对照
    rows = []
    for scen, sub, prof in (("G1", "production134", os.path.join(D, "standard_fracture158", "geo_profile.csv")),
                            ("S1", os.path.join("controls", "coupled_G1_S1"), os.path.join(D, "controls", "standard_sensitivity", "geo_ref_G1_S1", "geo_profile.csv")),
                            ("S2", os.path.join("controls", "coupled_G1_S2"), os.path.join(D, "controls", "standard_sensitivity", "geo_ref_G1_S2", "geo_profile.csv"))):
        gfun = profile_interp(prof)
        for cid in ("u020", "u041", "u043", "u052", "u062", "u127"):
            r = compute_indices(os.path.join(D, sub, f"{cid}_s1_actual"), gfun)
            r.update(group="地质情景", scenario=scen, case_id=cid); rows.append(r)
    for cd in sorted(glob.glob(os.path.join(D, "controls", "stress_dynamic30", "lambda*", "*_actual"))):
        lam = os.path.basename(os.path.dirname(cd)).replace("lambda", "")
        r = compute_indices(cd, g_layer)
        r.update(group="应力缩放", scenario=lam, case_id=os.path.basename(cd)[:4]); rows.append(r)
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(outdir, "pc_index_scenarios.csv"), index=False, encoding="utf-8-sig")
    for grp, s in sc.groupby("group"):
        print(f"== {grp} (n={len(s)})  秩相关: P_p {spearmanr(s.P_p, s.Np_30d_m3).statistic:+.3f}   P_C {spearmanr(s.P_C, s.Np_30d_m3).statistic:+.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "pc_out")
