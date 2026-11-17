"""步骤4：双甜点匹配——把工程甜点（支撑后缝面在各层的分布）与地质甜点（标准缝扫描 g）叠合，
并用 134 例耦合产能检验叠合是否解释了实际产能。

核心量（均按单侧缝面面积）
  g(MD)       标准缝扫描得到的单位缝面积 30 d 累产，m³/m²（地质甜点剖面）
  P_z         接触产能势 = Σ_K A_z,K · g_K，z ∈ {有效支撑, 部分单层, 无支撑}，m³
  ḡ_c         有效支撑区接触的平均地质供液能力 = P_有效 / A_p
  g_inj       射孔处的地质供液能力 g(MD_inj)
  M           匹配系数 = ḡ_c / g_inj（<1：支撑区落到了比射孔层差的层）
  P_近井      射孔周围 R_NEAR 内缝面（不分导流区）的接触产能势；其余三项只计近井区以外
  N̂           叠合预测 = β_近井·P_近井 + β_有效·P_有效,远 + β_部分·P_部分,远 + β_无·P_无,远（NNLS，量纲一）
  b、c        幂律回归 ln N_p = a + b·ln A_p + c·ln ḡ_c 的弹性系数：产能对工程甜点、对接触地质的敏感程度

输出  tables/dual_134.csv、tables/dual_fit.json、tables/selection_compare.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

import dss_common as c

Q_E = 2 / 3          # 工程甜点：A_p 不低于批次 2/3 分位
Q_G = 2 / 3          # 地质甜点：g 不低于长7段（按厚度加权）2/3 分位
TOP_K = 10           # 选层对比：各判据选出的前 10 个注入点与实际产能前 10 的重合数


def geo_profile(df: pd.DataFrame) -> tuple[pd.DataFrame, callable]:
    gp = pd.read_csv(c.GEO_DIR / "geo_profile.csv", encoding="utf-8-sig")
    gp = gp[gp.status == "ok"].sort_values("MD_m")
    if len(gp)!=158 or gp.MD_m.duplicated().any():
        raise ValueError('Main matching requires all 158 unique standard-fracture results')
    col = "g_30d_m3_per_m2" if "g_30d_m3_per_m2" in gp else "g_end_m3_per_m2"
    f = lambda md: np.interp(md, gp.MD_m.values, gp[col].values)   # 两端外取端值
    return gp.rename(columns={col: "g"}), f


def weighted_quantile(v, w, q):
    i = np.argsort(v)
    cw = np.cumsum(w[i]) / w.sum()
    return float(v[i][np.searchsorted(cw, q)])


def blocked_prediction(X, y, depth, block_m=10.0, buffer_m=5.0):
    """Contiguous held-out depth blocks with a purge buffer; no held-out y in fitting."""
    groups=np.floor((depth-depth.min())/block_m).astype(int)
    pred=np.full(len(y),np.nan)
    folds=[]
    for group in np.unique(groups):
        test=groups==group
        lo,hi=depth[test].min(),depth[test].max()
        train=(depth<lo-buffer_m)|(depth>hi+buffer_m)
        if train.sum()<8:
            raise ValueError('Not enough training depths after buffer exclusion')
        beta=nnls(X[train],y[train])[0]
        pred[test]=X[test]@beta
        folds.append({'group':int(group),'test_u':[float(lo),float(hi)],
                      'train_n':int(train.sum()),'test_n':int(test.sum()),'beta':beta.tolist()})
    return pred,folds


def main() -> None:
    c.ensure_out()
    df = c.layers()
    eng = pd.read_csv(c.TAB / "eng_134.csv", encoding="utf-8-sig")
    prior=c.PROJECT/'research/b106_chapter2_coupled_revision_20261102/evidence/all_134_verified.csv'
    flags=pd.read_csv(prior)[['case_id','pressure_flag']]
    eng=eng.merge(flags,on='case_id',validate='one_to_one')
    location_file=c.OUT.parent.parent/'evidence/main134_pressure_locations.csv'
    locations=pd.read_csv(location_file)[['case_id','flagged_open_channel_cells']]
    eng=eng.merge(locations,on='case_id',validate='one_to_one')
    eng['open_channel_pressure_flag']=eng.flagged_open_channel_cells>0
    lay = pd.read_csv(c.TAB / "eng_layers_134.csv", encoding="utf-8-sig")
    gp, g = geo_profile(df)
    # Thickness-average the standardized response within each layer.
    df["g_K"] = [float(np.trapezoid(g(np.linspace(r.top_MD_m,r.bot_MD_m,25)),
                       np.linspace(r.top_MD_m,r.bot_MD_m,25))/(r.bot_MD_m-r.top_MD_m)) for r in df.itertuples()]
    lay = lay.merge(df[["K", "g_K"]], on="K", how="left")
    ext=lay.K<0
    lay.loc[ext,'g_K']=g(lay.loc[ext,'g_sample_MD_m'])
    if not np.isfinite(lay.g_K).all():raise ValueError('Missing geological response for contact area')
    ZN = [v[:-3] for v in lay.columns if v.startswith('A_') and v.endswith('_m2')]
    for z in ZN:
        lay[f"P_{z}"] = lay[f"{z}_m2"] * lay.g_K
    P = lay.groupby("case_id")[[f"P_{z}" for z in ZN]].sum()
    d = eng.merge(P, left_on="case_id", right_index=True)
    d["g_inj"] = g(d.inj_MD_m.values)
    d["g_c"] = d.P_A_p / d.A_p_m2.where(d.A_p_m2 > 0)
    d["g_f"] = d.P_A_f / d.A_f_m2
    d["M"] = d.g_c / d.g_inj
    # 阈值：工程按批次分位；地质按长7段剖面（厚度加权），不依赖哪些位置被射孔
    c7 = df[df.K >= 41]
    E_th = float(d.A_p_m2.quantile(Q_E))
    G_th = weighted_quantile(c7.g_K.values, c7.h_m.values if "h_m" in c7 else (c7.bot_MD_m - c7.top_MD_m).values, Q_G)
    no_screenout=d.t_screenout_s.isna() if 't_screenout_s' in d else np.ones(len(d),bool)
    d["E_high"] = (d.A_p_m2 >= E_th) & no_screenout
    d["Gc_high"] = d.g_c >= G_th
    d["Ginj_high"] = d.g_inj >= G_th
    d["dss_class"] = np.select([d.E_high & d.Gc_high, d.E_high & ~d.Gc_high, ~d.E_high & d.Gc_high],
                               ["双甜点", "工程甜点", "接触地质甜点"], "双非")
    fit = {"E_th_m2": E_th, "G_th_m3_per_m2": G_th, "Q_E": Q_E, "Q_G": Q_G,
           'scope':'Deterministic depth scan in one frozen geology; no independent-sample significance test.',
           'near_radius_m':5,'radius_choice':'Predeclared 5 m; 2/10 m are sensitivity, not outcome-based tuning.',
           'area_definition':'Single planar production control-volume area; includes flagged external copy regions.'}
    cp = c.COUPLED_DIR / "runs_summary.csv"
    if cp.exists():
        d = d.merge(c.coupled_summary(), on="case_id", how="left")
        if len(d)!=134 or d[['Np_actual_m3','Np_infinite_m3']].isna().any().any():
            raise ValueError('Main matching requires both completed production modes for all 134 cases')
        ok = d.Np_actual_m3.notna()
        TERMS = ["P_A_near", "P_A_p_far", "P_A_part_far", "P_A_un_far"]
        X = d.loc[ok, TERMS].values
        y = d.loc[ok, "Np_actual_m3"].values
        beta, _ = nnls(X, y)
        d["Np_hat_m3"] = d[TERMS].values @ beta
        # 留一交叉验证：每例用其余例拟合的 β 预测，检验叠合关系不是过拟合
        loo = np.array([X[i] @ nnls(np.delete(X, i, 0), np.delete(y, i))[0] for i in range(len(y))])
        d.loc[ok,'Np_hat_LOO_m3']=loo
        depth=d.loc[ok,'u_s_m'].values
        blocked,folds=blocked_prediction(X,y,depth)
        blocked20,folds20=blocked_prediction(X,y,depth,block_m=20)
        d.loc[ok,'Np_hat_blocked_m3']=blocked
        d.loc[ok,'Np_hat_blocked20_m3']=blocked20
        fit['blocked_validation']={'block_m':10,'buffer_m':5,'folds':folds,
             'spearman':float(spearmanr(blocked,y)[0]),
             'RMSE_m3':float(np.sqrt(np.mean((blocked-y)**2))),
             'R2_log':float(1-np.sum((np.log(y)-np.log(np.maximum(blocked,1e-12)))**2)/np.sum((np.log(y)-np.log(y).mean())**2)),
             'block20_spearman':float(spearmanr(blocked20,y)[0]),'folds20':folds20,
             'limitation':'Within-well spatial transfer only; overlapping fracture footprints can remain correlated.'}
        clean=~d.loc[ok,'pressure_flag'].to_numpy(dtype=bool)
        pred_clean,folds_clean=blocked_prediction(X[clean],y[clean],depth[clean])
        fit['unflagged_subset']={'n':int(clean.sum()),'blocked_spearman':float(spearmanr(pred_clean,y[clean])[0]),
              'blocked_RMSE_m3':float(np.sqrt(np.mean((pred_clean-y[clean])**2))),
              'retrained_excluding_flagged_cases':True,'folds':folds_clean}
        channel_clean=~d.loc[ok,'open_channel_pressure_flag'].to_numpy(dtype=bool)
        pred_channel_clean,folds_channel_clean=blocked_prediction(X[channel_clean],y[channel_clean],depth[channel_clean])
        fit['open_channel_clean_subset']={'n':int(channel_clean.sum()),
              'blocked_spearman':float(spearmanr(pred_channel_clean,y[channel_clean])[0]),
              'blocked_RMSE_m3':float(np.sqrt(np.mean((pred_channel_clean-y[channel_clean])**2))),
              'excluded_cases':d.loc[ok].loc[~channel_clean,'case_id'].tolist(),
              'folds':folds_channel_clean,'interpretation':'Separate sensitivity to flagged open-channel cells; remaining near-tip/contact flags are retained, not declared physically validated.'}
        # Check whether ranking is driven by direct contact with imputed bottom layers.
        imputed_contact_ids=set(lay.loc[((lay.K>=133)|(lay.K<0)) & (lay.A_f_m2>0),'case_id'])
        native_contact=~d.loc[ok,'case_id'].isin(imputed_contact_ids).to_numpy()
        pred_native,folds_native=blocked_prediction(X[native_contact],y[native_contact],depth[native_contact])
        fit['native_contact_subset']={'n':int(native_contact.sum()),
              'blocked_spearman':float(spearmanr(pred_native,y[native_contact])[0]),
              'blocked_RMSE_m3':float(np.sqrt(np.mean((pred_native-y[native_contact])**2))),
              'support_potential_spearman':float(spearmanr(d.loc[ok].loc[native_contact,'P_A_p'],y[native_contact])[0]),
              'injection_geology_spearman':float(spearmanr(d.loc[ok].loc[native_contact,'g_inj'],y[native_contact])[0]),
              'excluded_cases':sorted(imputed_contact_ids),'folds':folds_native,
              'definition':'No fracture-face contact with K>=133 or K<0. Same 10 m block and 5 m buffer; refitted within subset.',
              'limitation':'Direct-contact restriction only; background 3D matrix supply and other parameter assumptions remain.'}
        native_table=d.loc[ok].loc[native_contact,['case_id','u_s_m','inj_MD_m','Np_actual_m3']].copy()
        native_table['Np_hat_blocked_subset_m3']=pred_native
        native_table.to_csv(c.TAB/'native_contact_validation.csv',index=False,encoding='utf-8-sig')
        radius_rows=[]
        for radius in (2,5,10):
            terms=[f'P_A_near_r{radius}',f'P_A_p_far_r{radius}',f'P_A_part_far_r{radius}',f'P_A_un_far_r{radius}']
            xr=d.loc[ok,terms].values
            pr,_=blocked_prediction(xr,y,depth)
            radius_rows.append({'radius_m':radius,'blocked_spearman':float(spearmanr(pr,y)[0]),
                                'RMSE_m3':float(np.sqrt(np.mean((pr-y)**2)))})
        fit['near_radius_sensitivity']=radius_rows
        okinf = d.Np_infinite_m3.notna()
        b_inf = float(np.sum(d.loc[okinf, "P_A_f"] * d.loc[okinf, "Np_infinite_m3"]) / np.sum(d.loc[okinf, "P_A_f"] ** 2))
        res = np.log(y) - np.log(np.maximum(d.loc[ok, "Np_hat_m3"].values, 1e-12))
        okp = ok & (d.A_p_m2 > 0) & (d.g_c > 0)
        A = np.column_stack([np.ones(okp.sum()), np.log(d.loc[okp, "A_p_m2"]), np.log(d.loc[okp, "g_c"])])
        coef, *_ = np.linalg.lstsq(A, np.log(d.loc[okp, "Np_actual_m3"]), rcond=None)
        fit["powerlaw"] = {"a": float(coef[0]), "b_engineering": float(coef[1]), "c_geology": float(coef[2]),
                           "n": int(okp.sum())}
        fit.update(n=int(ok.sum()), beta={"近井": beta[0], "有效支撑": beta[1], "部分单层": beta[2], "无支撑": beta[3]},
                   R2_log=float(1 - np.sum(res**2) / np.sum((np.log(y)-np.log(y).mean())**2)),
                   spearman_hat=float(spearmanr(d.loc[ok, "Np_hat_m3"], y)[0]),
                   spearman_loo=float(spearmanr(loo, y)[0]),
                   beta_infinite=b_inf,
                   spearman_infinite=float(spearmanr(d.loc[okinf, "P_A_f"], d.loc[okinf, "Np_infinite_m3"])[0]))
        # 对数分解：ln N_p = ln A_p + ln ḡ_c + 残差 → 各项方差占比（工程 vs 地质 vs 导流/窜流）
        lnA, lnG = np.log(d.loc[ok, "A_p_m2"].clip(lower=1)), np.log(d.loc[ok, "g_c"].fillna(d.g_f[ok]))
        lnr = np.log(y) - lnA - lnG
        cov = np.cov(np.vstack([lnA, lnG, lnr]))
        fit["var_share_lnNp"] = {k: float((cov[i].sum()) / cov.sum())
                                 for i, k in enumerate(("工程（ln A_p）", "接触地质（ln ḡ_c）", "其余（导流、窜流）"))}
        fit['variance_interpretation']='Signed algebraic covariance shares; not independent causal contributions or explained-variance percentages.'
        # 选层判据对比：与实际产能前 TOP_K 的重合数及 Spearman
        top = set(d.loc[ok].nlargest(TOP_K, "Np_actual_m3").case_id)
        crit = {"测井甜点（φ·So）": d.inj_K.map(df.set_index("K").eval("phi_pct * So_log")),
                "地质甜点 g_inj": d.g_inj, "工程甜点 A_p": d.A_p_m2,
                "支撑接触产能势":d.P_A_p, "四项叠合（分块验证）": d.Np_hat_blocked_m3,
                "四项叠合（拟合内）":d.Np_hat_m3}
        rows = []
        for k, v in crit.items():
            v = pd.Series(np.asarray(v, float), index=d.index)
            pick = set(d.loc[v[ok].nlargest(TOP_K).index, "case_id"])
            mean_pick=float(d.loc[d.case_id.isin(pick),'Np_actual_m3'].mean())
            optimum=float(d.loc[d.case_id.isin(top),'Np_actual_m3'].mean())
            rows.append({"判据": k, f"前{TOP_K}重合数": len(pick & top), "Spearman_vs_Np": float(spearmanr(v[ok], y)[0]),
                         'selected_mean_Np_m3':mean_pick,'optimal_mean_Np_m3':optimum,
                         'relative_regret':1-mean_pick/optimum,'selected_cases':','.join(sorted(pick))})
        pd.DataFrame(rows).to_csv(c.TAB / "selection_compare.csv", index=False, encoding="utf-8-sig")
        print(pd.DataFrame(rows).round(3).to_string(index=False))
    sensitivity=[]
    for q in (.5,2/3,.75):
        et=float(d.A_p_m2.quantile(q))
        gt=weighted_quantile(c7.g_K.values,(c7.bot_MD_m-c7.top_MD_m).values,q)
        highE=(d.A_p_m2>=et)&no_screenout;highG=d.g_c>=gt
        sensitivity.append({'quantile':q,'E_th':et,'G_th':gt,'dual_n':int((highE&highG).sum()),
                            'dual_cases':d.loc[highE&highG,'case_id'].tolist()})
    fit['threshold_sensitivity']=sensitivity
    lay.to_csv(c.TAB/'dual_layer_potentials.csv',index=False,encoding='utf-8-sig')
    d.to_csv(c.TAB / "dual_134.csv", index=False, encoding="utf-8-sig")
    gp.to_csv(c.TAB / "geo_profile_used.csv", index=False, encoding="utf-8-sig")
    (c.TAB / "dual_fit.json").write_text(json.dumps(fit, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(fit, ensure_ascii=False, indent=1, default=float))
    print(d.dss_class.value_counts().to_string())


if __name__ == "__main__":
    main()
