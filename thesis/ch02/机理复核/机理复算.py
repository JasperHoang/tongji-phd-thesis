"""凭 v15 冻结档案独立复算第二章证据、定压截面与代表单元。单位采用 SI。"""
from pathlib import Path
from decimal import Decimal, localcontext
import hashlib
import json
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import binomtest


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
EVI = ROOT / "_外部项目归档/第二章PL3D稳健性补强/20261110_公式与代码核对/证据"
LAYERS = EVI / "分层输入/57层输入.csv"
FIELD = EVI / "分层输入/stress_field.npz"
E = 11.383333e9
NU = 0.284967
EP = E / (1 - NU**2)
H = 0.5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    def python_scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=python_scalar), encoding="utf8")


def table(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def sign_test(values, reference=0.5):
    values = np.asarray(values, dtype=float)
    assert values.size and np.isfinite(values).all()
    lo = int((values < reference).sum())
    hi = int((values > reference).sum())
    ti = len(values) - lo - hi
    n=lo+hi
    p=binomtest(lo,n).pvalue if n else None
    result=dict(lower=lo,higher=hi,tie=ti,n=len(values),median=float(np.median(values)),p_two_sided=p)
    if p==0:
        # 避免把双精度下溢写成 p=0。二项分布 p0=1/2 时精确双侧尾为有理数。
        numerator=2*sum(comb(n,k) for k in range(min(lo,hi)+1))
        with localcontext() as ctx:
            ctx.prec=12
            result.update(p_two_sided=None,p_scientific=format(Decimal(numerator)/Decimal(2**n),".8E"))
    return result


def stiffness(centers, h=H):
    """平面应变，等长常位移不连续单元中心配点，开度乘刚度得到净压力。"""
    centers = np.asarray(centers, dtype=float)
    assert np.allclose(np.diff(centers), h)
    a = h / 2
    d = centers[:, None] - centers[None, :]
    return EP / (4 * np.pi) * (2 * a) / (a*a - d*d)


def layer_values(centers, layers):
    pos = np.clip(np.searchsorted(layers.z_top_m.to_numpy(), centers, side="right") - 1,
                  0, len(layers)-1)
    return layers.shmin_MPa.to_numpy()[pos] * 1e6


class Perturbation:
    """网格上的同一冻结合成闭合应力扰动，网格外或非节点直接报错。"""
    def __init__(self):
        with np.load(FIELD, allow_pickle=False) as d:
            self.x = d["x_m"]
            self.z = d["depth_m"]
            self.s = d["stress_background_pa"]

    def __call__(self, x, z):
        x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
        ix = np.rint((x-self.x[0])/(self.x[1]-self.x[0])).astype(int)
        iz = np.rint((z-self.z[0])/(self.z[1]-self.z[0])).astype(int)
        assert np.allclose(self.x[ix], x, rtol=0, atol=1e-5)
        assert np.allclose(self.z[iz], z, rtol=0, atol=1e-5)
        return self.s[iz, ix]


def midrank(x, controls):
    controls = np.asarray(controls)
    return float((np.count_nonzero(controls<x) + np.count_nonzero(controls==x)/2) / controls.size)


def section(layers):
    c = np.arange(2061., 2073.+0.01, H)
    c0 = c[:-1]
    s = layer_values(c, layers)
    s40 = s.copy()
    s40[(c>=2072)&(c<2074)] = 40e6
    w, w40, wl = [np.linalg.solve(stiffness(c), p - stress) for p,stress in
                   ((41e6,s), (41e6,s40), (40.6e6,s))]
    w0 = np.linalg.solve(stiffness(c0), 41e6-layer_values(c0, layers))
    table("定压截面_逐单元.csv",dict(depth_m=c,base_stress_MPa=s/1e6,
          base_41MPa_w_mm=1000*w,lower_barrier_41MPa_w_mm=1000*w40,
          base_40p6MPa_unconstrained_w_mm=1000*wl,previous_geometry_41MPa_w_mm=np.r_[1000*w0, np.nan]))
    e = (c[1:]+c[:-1])/2
    k,ks = [((n[:-1]+n[1:])/2)**3 for n in (w,w40)]
    i = np.flatnonzero(e==2072.25).item()
    table("定压截面_逐边.csv",dict(edge_center_m=e,base_wbar3_m3=k,lower_barrier_wbar3_m3=ks,
          common_reference_base=k/k.max(),common_reference_lower=ks/k.max(),
          own_reference_lower=ks/ks.max()))
    L=5.
    ecent=np.arange(-L+H/2,L,H)
    ell=4e6/EP*np.sqrt(L**2-ecent**2)
    cw=np.linalg.solve(stiffness(ecent),np.full(len(ecent),1e6))
    return dict(common_reference="原配置截面各连接算术平均开度立方的最大值",
                at_2072p5_base_mm=1000*w[-2],at_2072p5_lower_barrier_mm=1000*w40[-2],
                parent_geometry_2072p5_mm=1000*w0[-1],at_2073_base_mm=1000*w[-1],
                at_2073_lower_barrier_mm=1000*w40[-1],common_K_base=k[i]/k.max(),
                common_K_lower=ks[i]/k.max(),own_K_lower=ks[i]/ks.max(),
                common_ratio=ks[i]/k[i], ratio_of_independently_scaled=(ks[i]/ks.max())/(k[i]/k.max()),
                low_pressure_tip_pair_mm=(1000*wl[-2:]).tolist(),
                homogeneous_check_nearest_center_z_m=float(abs(ecent).min()),
                homogeneous_error_pct=100*abs(cw.max()/ell.max()-1),
                continuum_pressure_MPa=[41.0,40.6])


def checks(layers, perturbation):
    f=pd.read_csv(EVI/"交接/h1_3/first_failure_v15.csv")
    interfaces=layers.z_top_m.to_numpy()[1:][np.diff(layers.shmin_MPa.to_numpy())!=0]
    exact=[]
    for r in f.itertuples():
        seen_depths=set()
        for i in json.loads(r.first_failure_cell_ids):
            x = -0.5*(r.nx-1) + i%r.nx
            z = r.injection_depth_m + 0.5*(r.ny-1)*r.hy_m - (i//r.nx)*r.hy_m
            seen_depths.add(z)
            delta=abs(interfaces-z);near=interfaces[np.isclose(delta,delta.min())]
            b=near[0]
            s1,s2=layer_values([b-1e-4,b+1e-4],layers)
            # A centre on the interface is a separate geometric category.
            high=(z<b and s1>s2) or (z>b and s2>s1)
            vals=perturbation(np.arange(-40.,41.),np.full(81,z))
            residual=float(perturbation(x,z))
            exact.append(dict(run=r.run,injection_m=r.injection_depth_m,time_s=r.first_failure_time_s,
                cell=i,x_m=x,depth_m=z,nearest_interface_m=b,equidistant_interfaces_m=json.dumps(near.tolist()),
                distance_m=delta.min(),on_high_side=bool(high),
                direction_from_source="向下" if z>r.injection_depth_m else "向上",residual_MPa=residual/1e6,
                rank_within_solver_row_pm40m=midrank(residual,vals)))
        assert seen_depths==set(json.loads(r.first_failure_depths_m))
    df=pd.DataFrame(exact)
    table("首失效单元_逐位置.csv",df)
    uniq=df.drop_duplicates(["x_m","depth_m"])
    by_i=df.groupby("nearest_interface_m").agg(records=("cell","size"),t_min_s=("time_s","min"),t_max_s=("time_s","max")).reset_index()
    table("首失效层界_分组.csv",by_i)
    h1=pd.read_csv(EVI/"交接/h1_4/per_case_shift.csv")
    side=read_json(EVI/"诊断来源/outputs/interface_test_events/results_v2.json")["results"]["side|any"]["in_after_rise"]
    per_case=np.asarray(list(side["per_case"].values()))
    parents=pd.read_csv(EVI/"交接/h2_2/h2_2_parents.csv")
    parents=parents.loc[parents.comparison.eq("rise")]
    metrics={k:sign_test(parents["median_pct_"+k]) for k in ["K","w_m","K_over_halfwidth_bound","S_over_w"]}
    splits=pd.read_csv(EVI/"交接/h2_2/h2_2_split.csv")
    top=np.ones(len(splits),dtype=bool)
    for ref in ("mean","median"):
        top &= splits[ref+"_dlog_w3_over_K"] > np.maximum(splits[ref+"_dlog_S_over_w"],splits[ref+"_minus2_dlog_w"])
    cases=[]
    for depth in (2019,2067,2070,2079):
        d=read_json(EVI/f"交接/c1/z{depth}.json")
        a=d["B_failure"];b=d["T_failure"]
        cases.append(dict(injection_m=depth,base_time_s=a["time_s"],base_depths_m=json.dumps(a["depths_m"]),
            window_s=max(1.5*a["time_s"],a["time_s"]+5.0),new_time_s=b["time_s"] if b else None,
            new_depths_m=json.dumps(b["depths_m"]) if b else None,observed_to_s=d["endings"]["T"]["accepted_time_s"],
            new_stress_MPa=d["definition"]["replacement_stress_pa"]/1e6,
            old_stress_MPa=d["definition"]["layers"][0]["stress_pa"]/1e6))
    table("屏障应力对照_逐位置.csv",cases)
    radial=pd.read_csv(EVI/"径向/radial_validation.csv")
    rt=radial.loc[radial.h_m.eq(0.4)&radial.t_s.eq(30),
        ["regime","radius_error_pct","width_L2_error_pct","max_mass_error"]]
    flux=pd.read_csv(EVI/"通量/flux_systems.csv")
    vendor=flux[flux.family.isin(["v16","v17","v18"])]
    with np.load(EVI/"通量/代表系统_vendor.npz") as cap:
        ids=cap["ids"].astype(int)
        ix={v:i for i,v in enumerate(ids)}
        def index(x,z):
            return ix[int(round((2055.+40.-z)/H))*161 + 80 + x]
        fail=ix[13620]
        k14,k16=[(1000*cap["old_w"][[index(x,2053.0),index(x,2053.5)]].mean())**3 for x in (14,16)]
        rp=dict(cell=13620,x_m=16,depth_m=2053.0,parent_time_s=float(cap["old_time"]),trial_dt_s=float(cap["dt"]),
                old_opening_mm=1000*cap["old_w"][fail],trial_opening_mm=1000*cap["w"][fail],
                trial_pressure_MPa=cap["p"][fail]/1e6,old_pressure_MPa=cap["old_p"][fail]/1e6,
                trial_actual_min_pressure_MPa=np.min(cap["p"])/1e6,old_wbar3_x14_mm3=k14,old_wbar3_x16_mm3=k16,
                ratio_at_z2053p25=k14/k16)
    return dict(first_events=dict(records=len(df),injection_positions=len(f),unique_cells=len(uniq),
                on_high_side=int(df.on_high_side.sum()),offsets=df.distance_m.value_counts().sort_index().to_dict(),
                t_range_s=[float(df.time_s.min()),float(df.time_s.max())],
                unique_cell_rank_above_median=int((uniq.rank_within_solver_row_pm40m>0.5).sum()),
                unique_cell_median_percentile=float(uniq.rank_within_solver_row_pm40m.median())),
                proximity=sign_test(h1.indexed_obs_minus_null,0),
                pooled_staging_proximity=sign_test(h1.combined_obs_minus_null,0),
                tip_role=dict(n_cases=len(per_case),T_obs=float(per_case[:,0].mean()),
                    T_ref_MC=float(per_case[:,1].mean()),directions=side["case_sign_effect_vs_against"],
                    p=binomtest(29,36).pvalue),paired=metrics,
                mobility_largest_both=int(top.sum()),decomposition_cells=len(top),
                representative=rp,radial=rt.to_dict("records"),radial_max_mass=radial.max_mass_error.max(),
                frozen_systems=dict(n=len(vendor),infeasible_changes=int(vendor.infeasible_classification_changes.sum()),
                                    release_changes=int(vendor.release_classification_changes.sum())))


if __name__=="__main__":
    layers=pd.read_csv(LAYERS)
    result=checks(layers,Perturbation())
    result["plane_strain"]=section(layers)
    result["layer_table_sha256"]=hashlib.sha256(LAYERS.read_bytes()).hexdigest()
    write_json(OUT/"诊断与截面复核.json",result)
    print(json.dumps(result,ensure_ascii=False,default=float,indent=2))
