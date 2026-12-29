"""对已冻结事件及接受状态做同几何比较，另按注入位置合并以核查重复状态的影响。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np
import pandas as pd

from 机理复算 import EVI, LAYERS, OUT, Perturbation, sign_test, table, write_json


def sampled_boundaries(zrows, layers):
    pos=np.searchsorted(layers.z_top_m,zrows,side="right")-1
    # 与冻结的位置统计相同，以基础闭合应力或 Carter 系数的跳变区分合并层。
    s=layers.shmin_MPa.to_numpy()[pos.clip(0)]
    c=layers.C_L_m_sqrts.to_numpy()[pos.clip(0)]
    mask=(pos[:-1]>=0)&(pos[1:]>=0)&((np.diff(s)!=0)|(np.diff(c)!=0))
    return ((zrows[:-1]+zrows[1:])/2)[mask],np.diff(s)[mask]


def rise_classification(cc, tips, sd, alpha, depth_ref, layers):
    """方向+1向深部，旧通道侧的邻居索引是 tip+direction*nx。"""
    nx=len(np.unique(np.round(cc[:,0],9)))
    up=tips+nx
    down=tips-nx
    ok=(up<len(sd))&(down>=0)
    sup=sd[np.clip(up,0,len(sd)-1)]
    sdown=sd[np.clip(down,0,len(sd)-1)]
    direct=np.where(sup>sdown,-1,1)
    ok &= (alpha>=np.pi/3)&np.isfinite(sup)&np.isfinite(sdown)&(np.sign(sup)!=np.sign(sdown))
    bz,ds=sampled_boundaries(np.unique(np.round(depth_ref-cc[:,1],9)),layers)
    z=depth_ref-cc[tips,1]
    rel=(bz[None,:]-z[:,None])*direct[:,None]
    delta=abs(rel)
    idx=np.argmin(delta,axis=1)
    i=np.arange(len(tips))
    nearest=delta[i,idx]
    ties=(abs(delta-nearest[:,None])<=1e-9).sum(axis=1)>1
    ok &= ~((nearest<=1.)&ties)
    rise=(nearest<=1.)&(rel[i,idx]<=0)&(ds[idx]*direct>0)
    return nx,direct,ok,rise


def full_state(path, names):
    schema=json.loads(path.with_name(path.stem+"_schema.json").read_text(encoding="utf8"))
    attrs=schema["attributes"]
    with np.load(path,allow_pickle=False) as f:
        return {key:f[(attrs["mesh"]["attributes"]["CenterCoor"] if key=="xy" else attrs[key])["key"]]
                for key in names}


def audit_parent(row, field, layers):
    p,depth,t,fails=row
    attrs=full_state(Path(p),["xy","EltTip","sgndDist","alpha"])
    cc, tips, sd, alpha=(attrs[k] for k in ("xy","EltTip","sgndDist","alpha"))
    tips=tips.astype(int)
    if len(tips)!=len(alpha):
        raise ValueError("Parent arrays differ from the frozen cohort")
    flagged=np.isin(tips,fails)
    ctl=~flagged
    record=dict(parent_npz=p,injection_depth_m=depth,old_time_s=t,number_failure_positions=len(fails),
                failed_old_tips=int(flagged.sum()),reference_old_tips=int(ctl.sum()))
    if not flagged.any() or not ctl.any():
        return record
    residual=field(cc[tips,0],depth-cc[tips,1])
    other=np.sort(residual[ctl])
    a=residual[flagged]
    pct=(np.searchsorted(other,a,side="left")+np.searchsorted(other,a,side="right"))/(2*len(other))
    record.update(median_failed_percentile=float(np.median(pct)),
        median_failed_residual_MPa=np.median(a)/1e6,median_control_residual_MPa=np.median(other)/1e6)
    _,direction,ok,rise=rise_classification(cc,tips,sd,alpha,depth,layers)
    take=flagged&ok
    if take.any():
        obs=rise[take].mean()
        expected=0.
        for direction_value in (-1,1):
            group=ok&(direction==direction_value)
            nf=(take&group).sum()
            if nf:
                expected += nf*rise[group].mean()
        record["side_observed"]=obs
        record["side_expected_exact"]=expected/take.sum()
    return record


def main():
    tab=pd.read_parquet(EVI/"诊断来源/events/events.parquet",columns=["parent_match","cell_in_mesh",
        "event_type","case_depth_m","old_time_s","file_id","cell_id","parent_npz"])
    tab=tab.loc[tab.parent_match.eq("exact")&tab.cell_in_mesh&tab.event_type.isin(["infeasible","new_negative"])]
    files=pd.read_csv(EVI/"诊断来源/events/log_files.csv").set_index("file_id")
    tab=tab.assign(ref=files.loc[tab.file_id,"depth_reference_m"].to_numpy())
    cohort=pd.read_csv(EVI/"诊断来源/outputs/interface_test_events/parents.csv").set_index("parent")
    items=[]
    for (d,t),g in tab.groupby(["case_depth_m","old_time_s"]):
        if g.ref.nunique()!=1:
            continue
        name=min(g.parent_npz)
        if name in cohort.index:
            assert g.ref.iloc[0]==d and int(cohort.loc[name,"case"])==d
            items.append((name,float(d),float(t),np.unique(g.cell_id)))
    counts=json.loads((EVI/"诊断来源/outputs/interface_test_events/results_v2.json").read_text("utf8"))["counts"]
    assert len(items)==counts["parent_groups"] and len(cohort)-len(items)==counts["extra_npz_copies"]
    field=Perturbation()
    layers=pd.read_csv(LAYERS)
    # 只读各压缩状态的四个必要成员；并行等待磁盘，避免重复加载完整数值工作区。
    with ThreadPoolExecutor(max_workers=6) as pool:
        records=[]
        for n,rec in enumerate(pool.map(lambda row:audit_parent(row,field,layers),items),1):
            records.append(rec)
            if n%400==0:print(f"{n}/{len(items)}",flush=True)
    df=pd.DataFrame(records)
    table("同起始状态扰动_逐状态.csv",df)
    summarize(df)


def summarize(df):
    valid=df.dropna(subset=["median_failed_percentile"])
    positions=valid.groupby("injection_depth_m").agg(
        eligible_states=("old_time_s","size"),median_of_state_ranks=("median_failed_percentile","median"),
        mean_of_state_ranks=("median_failed_percentile","mean")).reset_index()
    table("同起始状态扰动_逐位置.csv",positions)
    side=df.dropna(subset=["side_observed","side_expected_exact"])
    case_side=side.groupby("injection_depth_m")[["side_observed","side_expected_exact"]].mean()
    report=dict(parent_archive_size=len(df),usable_states=len(valid),cases=len(positions),ties_method="midrank",
        comparison="同一起始状态其余旧尖端；以一次失效尖端集合的百分位中位数给每个状态一票",
        state_level=sign_test(valid.median_failed_percentile),
        case_level=sign_test(positions.median_of_state_ranks),case_level_mean_check=sign_test(positions.mean_of_state_ranks),
        states_are_repeated="同井位相邻时间的起始状态共享几何历史；推断另按注入位置汇总，均共享固定地质场。",
        side_exact=dict(states=len(side),n_positions=len(case_side),T_observed=case_side.side_observed.mean(),
                        T_expected_exact=case_side.side_expected_exact.mean(),
                        difference=sign_test(case_side.side_observed-case_side.side_expected_exact,0)))
    write_json(OUT/"同起始状态扰动复核.json",report)
    print(json.dumps(report,ensure_ascii=False,default=float))


if __name__=="__main__":
    main()
