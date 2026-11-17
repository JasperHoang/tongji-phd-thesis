"""步骤1：工程甜点刻画——134例支撑后缝形指标与支撑后形态分类（只读压裂快照与支撑剂场，不需要产能结果）。

输出
  tables/eng_134.csv          每例一行：缝面积、导流三区面积、支撑效率、支撑区几何与偏移、形态类别、甜点接触率
  tables/eng_layers_134.csv   每例×每K层：缝面积与三区面积（双甜点匹配用）

用法
  python s1_eng_metrics.py                 # 全部134例
  python s1_eng_metrics.py --cases u020    # 单例检查
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import ndimage

import dss_common as c

# 沿用附件中的展示阈值；本次计算固定，不按产量或展示分布调整。
A_MIN_SHARE = 0.05      # 有效支撑面积 < 5% 缝面积 → 支撑不足
MAJOR_SHARE = 0.15      # 连通块面积 ≥ 15% 有效支撑面积才算一个“主核”
SPLIT_DU = 4.0          # 两个主核形心深度差 > 4 m → 上下分离
ASPECT_LONG = 2.5       # 支撑区 L/H ≥ 2.5 → 水平长条
R_UP_LOW, R_UP_HIGH = 0.30, 0.70   # 有效支撑面积在射孔以上的份额：≤0.3 下偏，≥0.7 上偏
R_NEAR = 5.0            # 近井区半径（m）：射孔周围缝面不论导流高低都能以接近全压差供液，单列一项（敏感性 2/5/10 m）


def propped_class(m: dict) -> str:
    if m["A_p_m2"] < A_MIN_SHARE * m["A_f_m2"]:
        return "支撑不足"
    if m["n_core"] >= 2 and m["core_du_m"] > SPLIT_DU:
        return "上下分离"
    if m["L_p_m"] / max(m["H_p_m"], 0.5) >= ASPECT_LONG:
        return "水平长条"
    if m["r_up"] <= R_UP_LOW:
        return "下偏"
    if m["r_up"] >= R_UP_HIGH:
        return "上偏"
    return "近井对称"


def metrics(case_id: str, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    P = c.load_proppant(case_id)
    Z = c.zones(P)
    x, u, dA, us = P["x"], P["u"], P["dA"], P["us"]
    U = np.broadcast_to(u[:, None], Z.shape)
    X = np.broadcast_to(x[None, :], Z.shape)
    f, eff, part = Z >= 0, Z == 2, Z == 1
    near = f & (np.hypot(X - P["xs"], U - us) <= R_NEAR)
    A_f, A_p, A_part = f.sum() * dA, eff.sum() * dA, part.sum() * dA
    # 裂缝主体：开度加权横向宽度最大的行（与图2.11口径相同）
    k_body = int(np.argmax((P["w"] * f).sum(1)))
    m = {"case_id": case_id, "u_s_m": us, "inj_MD_m": float(c.to_MD(us)), "scheme": P["scheme_name"],
         "A_f_m2": A_f, "A_p_m2": A_p, "A_part_m2": A_part, "A_un_m2": A_f - A_p - A_part,
         "eta_p": A_p / A_f, "A_near_m2": near.sum() * dA, "body_MD_m": float(c.to_MD(u[k_body]))}
    rows_f = np.nonzero(f.any(1))[0]
    m["H_f_m"] = float(u[rows_f[-1]] - u[rows_f[0]] + (u[1] - u[0]))
    m["L_f_m"] = float(np.ptp(x[np.nonzero(f.any(0))[0]]) + (x[1] - x[0]))
    if eff.any():
        r, q = np.nonzero(eff.any(1))[0], np.nonzero(eff.any(0))[0]
        m.update(H_p_m=float(u[r[-1]] - u[r[0]] + (u[1] - u[0])), L_p_m=float(np.ptp(x[q]) + (x[1] - x[0])),
                 top_p_MD_m=float(c.to_MD(u[r[0]]-(u[1]-u[0])/2)), bot_p_MD_m=float(c.to_MD(u[r[-1]]+(u[1]-u[0])/2)),
                 cen_p_MD_m=float(c.to_MD(U[eff].mean())), du_p_m=float(U[eff].mean() - us),
                 r_up=float(((U[eff] < us).sum()+0.5*np.isclose(U[eff],us).sum())/eff.sum()),
                 body_p_MD_m=float(c.to_MD(u[int(np.argmax(eff.sum(1)))])))
        lab, n = ndimage.label(eff, structure=ndimage.generate_binary_structure(2, 1))
        sizes = ndimage.sum(eff, lab, range(1, n + 1)) * dA
        major = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= MAJOR_SHARE * A_p]
        cen = [U[lab == j].mean() for j in major[:2]]
        m.update(n_core=len(major), core_du_m=float(abs(cen[0] - cen[1])) if len(cen) == 2 else 0.0)
    else:
        m.update(H_p_m=0.0, L_p_m=0.0, top_p_MD_m=np.nan, bot_p_MD_m=np.nan, cen_p_MD_m=np.nan, du_p_m=np.nan,
                 r_up=np.nan, body_p_MD_m=np.nan, n_core=0, core_du_m=0.0)
    m["propped_class"] = propped_class(m)
    # 逐 K 层面积：每个 0.5 m 网格行按与各 K 层的重叠厚度分配（与产能模型 layer_props.row_properties 同一口径）
    hu = u[1] - u[0]
    t, btm = c.to_MD(u - hu / 2), c.to_MD(u + hu / 2)
    ov = np.clip(np.minimum(btm[:, None], df.bot_MD_m.values[None, :]) -
                 np.maximum(t[:, None], df.top_MD_m.values[None, :]), 0, None)
    Wt = ov / (btm - t)[:, None]                     # (n_rows, n_K)，层表以外的行权重和 < 1
    # Keep both external copy regions, explicitly flagged, rather than dropping area.
    upper=np.clip(np.minimum(btm,df.top_MD_m.iloc[0])-t,0,btm-t)/(btm-t)
    lower=np.clip(btm-np.maximum(t,df.bot_MD_m.iloc[-1]),0,btm-t)/(btm-t)
    Wt=np.column_stack([upper,Wt,lower])
    assert np.allclose(Wt.sum(1),1,atol=1e-10)
    allK=np.r_[-1,df.K.values,-2]
    masks=[(f,"A_f"),(eff,"A_p"),(part,"A_part"),(Z==0,"A_un"),(near,"A_near"),
           (eff&~near,"A_p_far"),(part&~near,"A_part_far"),((Z==0)&~near,"A_un_far")]
    for radius in (2,5,10):
        nr=f & (np.hypot(X-P['xs'],U-us)<=radius)
        masks.extend([(nr,f'A_near_r{radius}'),(eff&~nr,f'A_p_far_r{radius}'),
                      (part&~nr,f'A_part_far_r{radius}'),((Z==0)&~nr,f'A_un_far_r{radius}')])
    rec = []
    for z, name in masks:
        rec.append(pd.Series(Wt.T @ (z.sum(1) * dA), name=f"{name}_m2"))
    lay = pd.concat(rec, axis=1)
    lay.insert(0, "K", allK)
    lay.insert(0, "case_id", case_id)
    area_rows=f.sum(1)*dA
    mean_md=np.divide(Wt.T@(area_rows*c.to_MD(u)),Wt.T@area_rows,
                      out=np.full(len(allK),np.nan),where=(Wt.T@area_rows)>0)
    lay['g_sample_MD_m']=mean_md
    lay['is_beyond_table']=lay.K<0
    lay = lay[lay.A_f_m2 > 1e-9].reset_index(drop=True)
    m["A_beyond_table_m2"] = float(lay.loc[lay.is_beyond_table,'A_f_m2'].sum())
    assert abs(A_f-lay.A_f_m2.sum())<1e-7
    assert abs(A_p-lay.A_p_m2.sum())<1e-7
    gs = lay.K.isin(df.loc[df.ss_class.isin(c.GS_CLASSES), "K"])
    m["R_GS"] = float(lay.loc[gs, "A_f_m2"].sum() / A_f)
    m["R_GS_p"] = float(lay.loc[gs, "A_p_m2"].sum() / A_p) if A_p > 0 else np.nan
    inj = df.iloc[int(c.k_index(m["inj_MD_m"], df))]
    body = df.iloc[int(c.k_index(m["body_MD_m"], df))]
    m.update(inj_K=int(inj.K), inj_class=inj.ss_class, inj_sigma_MPa=float(inj.sigma_h_MPa),
             body_class=body.ss_class, body_sigma_MPa=float(body.sigma_h_MPa))
    if pd.notna(m["body_p_MD_m"]):
        bp = df.iloc[int(c.k_index(m["body_p_MD_m"], df))]
        m.update(body_p_class=bp.ss_class, body_p_sigma_MPa=float(bp.sigma_h_MPa))
    return m, lay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=c.CASES)
    args = ap.parse_args()
    c.ensure_out()
    df = c.layers()
    rows, lays = [], []
    for cid in args.cases:
        try:
            m, lay = metrics(cid, df)
            rows.append(m); lays.append(lay)
        except FileNotFoundError as e:
            print(f"{cid}: 缺支撑剂场，跳过（{e.filename}）")
    eng = pd.DataFrame(rows)
    summ = c.PROPPANT_DIR / "summary.csv"           # 支撑剂批次汇总里的压裂形态标签与脱砂时刻
    if summ.exists():
        s = pd.read_csv(summ, encoding="utf-8-sig")
        s = s[s.scheme == eng.scheme.iloc[0]][["case_id", "shape", "t_screenout_s", "retention"]]
        eng = eng.merge(s.rename(columns={"shape": "frac_class"}), on="case_id", how="left")
        eng.loc[eng.t_screenout_s.notna(),'propped_class']='支撑不足'
        eng['frac_class_4']=eng.frac_class.replace({'倒T型':'下T','正T型':'上T','正工字型':'工字',
             '倒工字型':'工字','长条形':'基础扩展','椭圆形':'基础扩展'}).fillna('未标注')
    eng.to_csv(c.TAB / "eng_134.csv", index=False, encoding="utf-8-sig")
    pd.concat(lays).to_csv(c.TAB / "eng_layers_134.csv", index=False, encoding="utf-8-sig")
    cols = ["case_id", "A_f_m2", "A_p_m2", "eta_p", "H_p_m", "L_p_m", "du_p_m", "r_up", "n_core",
            "propped_class", "R_GS", "R_GS_p", "inj_class", "body_class"]
    print(eng[[k for k in cols if k in eng]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
