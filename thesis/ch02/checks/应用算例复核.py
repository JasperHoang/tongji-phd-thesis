"""Read-only replay of chapter 2 geometry, domain extensions, path changes and 134 run acceptance records."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PUB=ROOT/"_发布打包/第二三章_GitHub_20261118/repository"
ST=ROOT/"_模拟计算/B106v16/studies"
HIST=PUB/"data/leakoff_120s"
SELECT=ROOT/"_模拟计算/B106_分层滤失_120s_20261111/practical_recovery_20261112/downstream_registry_v14/case_sources"
MD0=1818.
RATIO=143.38/143.31
sys.path.insert(0,str(PUB/"v16/code"))
from compare_supplement import front_distance
from morphology_rules import classify
from study_accounting import accepted_pauses


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def put(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def table(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(OUT/name,index=False,encoding="utf-8-sig",float_format="%.12g")
    return df


def journal(f):
    if not f.is_file():
        return
    with f.open(encoding="utf8") as it:
        for line in it:
            if line.strip():
                yield json.loads(line)


@lru_cache(maxsize=None)
def geometry(run,t):
    f=run/f"state_{t:05d}.000s.npz"
    with np.load(f,allow_pickle=False) as a:
        area=a["active"]*a["fill_fraction"]*a["hx_m"]*a["hy_m"]
        depth=a["depth_m"]
        k=a["native_grid_k"]
        active=a["active"].astype(bool)
        unique,ix=np.unique(depth,return_inverse=True)
        volume=a["aperture_m"]*active*a["hx_m"]*a["hy_m"]
        body=unique[np.argmax(np.bincount(ix,weights=volume))]
        layer,counts=np.unique(k[(depth==body)&active],return_counts=True)
        contact={int(i):area[k==i].sum() for i in np.unique(k[area>0])}
        bottom=a["front_segments_m"][:,[1,3]].max()
        assert np.isclose(a["time_s"],t,atol=1e-9,rtol=0)
        cls=classify(f,.6,1.)[0]
        return dict(shape=cls,area=float(area.sum()),volume=float(volume.sum()),body_md=float(MD0+RATIO*body),
                    body_K=int(layer[np.argmax(counts)]),bottom_md=float(MD0+RATIO*bottom),layers=contact,
                    path=f,nx=int(a["nx"]),ny=int(a["ny"]),hy=float(a["hy_m"]),deep=float(depth.max()))


@lru_cache(maxsize=None)
def downstream(group,case,old=False):
    d=HIST if old else ST/"downstream"/group
    src=d/"predictions"/(case+"_initial_fields.npz")
    with np.load(src,allow_pickle=False) as a:
        pc=float(np.sum(a["g_m3_per_m2"]*a["d"])*a["hx_m"]*a["hz_m"])
    fr=read(d/"predictions/prediction_freeze.json")
    frozen=next(row for row in fr["cases"] if row["case_id"]==case)
    assert np.isclose(pc,frozen["P_C_m3"],rtol=1e-11)
    p=d/"productivity"/(case+"_s1_actual")
    s=read(p/"summary.json")
    frame=pd.read_csv(p/"timeseries.csv",float_precision="round_trip")
    assert abs(frame.t_day.iat[-1]-30)<1e-8
    q30=float(np.sum(frame.q_res_m3d*frame.dt_s/(s["config"]["fluid"]["B_o"]*86400)))
    assert np.isclose(q30, s["report"]["30d"]["Np_sc_m3"],rtol=1e-11)
    return pc,q30


def compare(a,b,t):
    x,y=geometry(a,t),geometry(b,t)
    layer_d={k:y["layers"].get(k,0)-x["layers"].get(k,0) for k in x["layers"].keys()|y["layers"].keys()}
    distance,_=front_distance(x["path"],y["path"])
    area=y["area"]/x["area"]-1.
    volume=y["volume"]/x["volume"]-1.
    l1=sum(abs(v) for v in layer_d.values())/x["area"]
    same_class=x["shape"]==y["shape"]
    passed=bool(abs(area)<=.05 and abs(volume)<=.03 and l1<=.1 and distance<=1 and same_class)
    return dict(面积相对差_pct=100*area,液量相对差_pct=100*volume,逐层面积L1_pct=100*l1,
                前缘平均距离_m=distance,主体层_参照=x["body_K"],主体层_变体=y["body_K"],形态_参照=x["shape"],形态_变体=y["shape"],
                深侧前缘MD差_m=y["bottom_md"]-x["bottom_md"],五项通过=passed),layer_d


def raw_controls():
    reg=read(ST/"registry.json")
    groups=("S1_mesh_dy0.25","S2_dt_half","S3_domain_down20")
    compare_rows=[]; layers=[]; seed_rows=[]
    for group in groups:
        for pair in reg["studies"][group]["pairs"]:
            c=pair["case"];ref=ST/pair["ref_output"];var=ST/pair["var_output"]
            for t in (30,60,90,120):
                r,dl=compare(ref,var,t)
                info={"组别":group,"位置":c,"测深_m":MD0+RATIO*int(c[1:]),"时刻_s":t}
                if t==120:
                    pr,qr=downstream("_ref",c);pv,qv=downstream(group,c)
                    r.update(产前指标_参照_m3=pr,产前指标_变体_m3=pv,产前指标变化_pct=100*(pv/pr-1),
                             累产_参照_m3=qr,累产_变体_m3=qv,累产变化_pct=100*(qv/qr-1),
                             全部前缘暂缓_参照_s=accepted_pauses(ref)["all_pauses"]["seconds"],
                             全部前缘暂缓_变体_s=accepted_pauses(var)["all_pauses"]["seconds"])
                compare_rows.append({**info,**r})
                layers.extend({**info,"层号":k,"接触面积变化_m2":val} for k,val in sorted(dl.items()))
    for c in sorted(reg["shared_refs"]):
        old=HIST/"hydraulic"/c;ref=ST/"runs/_ref"/(c+"_ref")
        r,dl=compare(old,ref,120)
        pr,qr=downstream("_ref",c,old=True);pv,qv=downstream("_ref",c)
        seed_rows.append({"组别":"从种子重算","位置":c,"测深_m":MD0+RATIO*int(c[1:]),"时刻_s":120,**r,
                          "产前指标变化_pct":100*(pv/pr-1),"累产变化_pct":100*(qv/qr-1)})
    data=table("配对接受状态_44组时刻.csv",compare_rows)
    seed=table("原算例与重算_15例.csv",seed_rows)
    table("逐原生层差额.csv",layers)
    keys=["面积相对差_pct","液量相对差_pct","逐层面积L1_pct","前缘平均距离_m","产前指标变化_pct","累产变化_pct"]
    stats=[]
    for label,df in pd.concat([data[data.时刻_s==120],seed]).groupby("组别"):
        for k in keys:
            col=df[k]; ax=col.abs()
            stats.append(dict(组别=label,指标=k,n=len(df),最小=col.min(),最大=col.max(),绝对值最小=ax.min(),绝对值最大=ax.max()))
        stats.append(dict(组别=label,指标="全部水力判据通过数",n=len(df),最小=df.五项通过.sum()))
        stats.append(dict(组别=label,指标="形态和主体K同时不变",n=len(df),最小=((df.形态_参照==df.形态_变体)&(df.主体层_参照==df.主体层_变体)).sum()))
    table("表2.16_底数.csv",stats)
    return data,seed


def grid_audit():
    rows=[]
    for c in ["u094","u100","u101"]:
        item=read(SELECT/(c+".json"))
        for lbl,run in [("原134组",Path(item["hydraulic_directory"])),
                        ("种子基准",ST/"runs/_ref"/(c+"_ref")),("扩域",ST/"runs/S3_domain_down20"/(c+"_var"))]:
            cfg=read(run/"config.json")
            geo=geometry(run,120); idx=read(run/"accepted_history/index.json")["steps"]
            keys={tuple(s["state_key"]):s for s in idx}
            assert cfg["mesh"]["ny"]==geo["ny"] and cfg["mesh"]["nx"]==geo["nx"]
            assert abs(cfg["mesh"]["depth_reference_m"]-cfg["mesh"]["y_bounds_m"][0]-geo["deep"])<1e-8
            bd={}; ids=set()
            for f in ["boundary_limited_recovery/calls.jsonl","terminal_boundary_recovery/calls.jsonl"]:
                for row in journal(run/f):
                    key=tuple(row.get("state_key",()))
                    if not row.get("returned_to_original_outer") or key not in keys:continue
                    assert row["original_status"]==12
                    bd[key]=keys[key]["dt_s"];ids.update(row.get("boundary_candidate_ids",[]))
            if lbl=="原134组":
                meta=item["boundary_limited_metadata"]; total=float(item["accepted_recovery_time_s"])
                assert len(bd)==meta["boundary_pause_steps"] and abs(sum(bd.values())-meta["boundary_pause_time_s"])<1e-7
            else:
                ac=accepted_pauses(run);total=ac["all_pauses"]["seconds"]
                assert abs(sum(bd.values())-ac["boundary"]["seconds"])<1e-7
            starts=[keys[key]["old_time_s"] for key in bd]
            rows.append({"位置":c,"来源":lbl,"测深_m":MD0+int(c[1:])*RATIO,"网格nx":geo["nx"],"网格ny":geo["ny"],
                         "深侧末行中心_模型深度_m":geo["deep"],"深侧末行中心_MD_m":MD0+RATIO*geo["deep"],
                         "深侧网格外缘_MD_m":MD0+RATIO*(geo["deep"]+.5*geo["hy"]),
                         "末态下前缘_MD_m":geo["bottom_md"],"首次边界暂缓开始_s":min(starts) if starts else None,
                         "边界暂缓接受步":len(bd),"边界暂缓_s":sum(bd.values()),"全部暂缓_s":total,"边界候选单元":",".join(map(str,sorted(ids))),
                         "末态面积_m2":geo["area"],"末态液量_m3":geo["volume"],"路径":str(run)})
    return table("扩域三例_输入与原始接受历史.csv",rows)


def branch_audit():
    rows=[]; first=[]
    for c in ["u025","u033"]:
        old=Path(read(SELECT/(c+".json"))["hydraulic_directory"])
        new=ST/"runs/_ref"/(c+"_ref")
        seed_orig=Path(read(old/"continuation_manifest.json")["source"])
        both=[]
        for name,run,early in [("原134组",old,seed_orig),("从种子重算",new,new)]:
            idx=read(run/"accepted_history/index.json")["steps"]
            cs=read(run/"front_pause_summary.json")
            paused={tuple(k) for k in cs["accepted_state_keys"]}
            hist=pd.read_csv(run/"history.csv",float_precision="round_trip").to_dict("records")
            assert len(hist)==len(idx)
            for s,h in zip(idx,hist):
                assert abs(float(h["time_s"])-s["time_s"])<1e-8
                key=tuple(s["state_key"]); t=s["time_s"]; dt=s.get("dt_s",0)
                rows.append(dict(位置=c,来源=name,时刻_s=t,起始时刻_s=t-dt,步长_s=dt,原轮廓暂缓=key in paused,
                                 面积_m2=h["area_m2"],液量_m3=h["volume_m3"],开度哈希=key[1],压力哈希=key[2]))
            records=[rec for rec in journal(early/"actual_attempt_journal.jsonl") if rec["stage"]=="attempt_return" and abs(rec["old_time_s"]-idx[0]["time_s"])<1e-10]
            both.append((idx[0]["state_key"],idx[1]["state_key"]))
            first.append(dict(位置=c,来源=name,首步起始时刻_s=idx[0]["time_s"],首候选步长_s=records[0]["forwarded_dt_s"],
                              首外层返回状态=records[0]["returned_status"],首次接受_s=idx[1]["time_s"],实际步长_s=idx[1]["dt_s"],
                              首次接受暂缓=tuple(idx[1]["state_key"]) in paused,原始面积_m2=hist[0]["area_m2"],
                              首次接受面积_m2=hist[1]["area_m2"],原始拒步数=sum(r["returned_status"]!=1 for r in records[:next(i for i,r in enumerate(records) if r["returned_status"]==1)]),
                              全部暂缓_s=sum(s.get("dt_s",0) for s in idx if tuple(s["state_key"]) in paused),暂缓步数=sum(tuple(s["state_key"]) in paused for s in idx),
                              首次暂缓开始_s=min(s["old_time_s"] for s in idx if tuple(s["state_key"]) in paused),
                              源日志=str(early/"actual_attempt_journal.jsonl")))
        assert both[0][0]==both[1][0] and both[0][1]!=both[1][1]
    table("重算分叉_接受状态与逐步暂缓.csv",rows)
    return table("从种子重算_首次分叉.csv",first)


def original_audit():
    rows=[]
    for f in sorted(SELECT.glob("u???.json")):
        c=f.stem;j=read(f);p=HIST/"hydraulic"/c; cert=read(p/"hydraulic_acceptance.json");hist=pd.read_csv(p/"history.csv")
        assert cert["passed"] and cert["time_s"]==120 and abs(hist.time_s.iat[-1]-120)<1e-8
        q=dict(位置=c,测深_m=MD0+RATIO*int(c[1:]),方法=j["selected_method"],暂缓步=j["accepted_recovery_steps"],
               暂缓_s=j["accepted_recovery_time_s"],边界暂缓_s=(j.get("boundary_limited_metadata") or {}).get("boundary_pause_time_s",0.),
               终态体积平衡相对误差=abs(hist.mass_relative_error.iat[-1]),接受历史体积平衡相对误差=cert["max_global_mass_relative_error"],
               最低压力_MPa=cert["min_fluid_pressure_pa"]/1.e6,局部残差比=cert["max_local_L1_residual_over_injected_step_volume"])
        rows.append(q)
    frame=table("正式134位置验收与暂缓.csv",rows)
    assert len(frame)==134 and frame.位置.nunique()==134
    stats={"n":len(frame),"方法":dict(Counter(frame.方法)),"有暂缓":int((frame.暂缓_s>0).sum()),"边界暂缓":int((frame.边界暂缓_s>0).sum()),
           "全134_暂缓四分位及最大_s":frame.暂缓_s.quantile([.25,.5,.75,1.]).to_list(),
           "有暂缓的131_四分位及最大_s":frame[frame.暂缓_s>0].暂缓_s.quantile([.25,.5,.75,1.]).to_list(),
           "超60秒_位置":frame.loc[frame.暂缓_s>60,"位置"].tolist(),"终态误差最大":float(frame.终态体积平衡相对误差.max()),
           "历史误差最大":float(frame.接受历史体积平衡相对误差.max()),"历史最低绝对压力_MPa":float(frame.最低压力_MPa.min()),
           "局部残差比最大":float(frame.局部残差比.max())}
    put("正式134位置核查.json",stats)
    return stats


if __name__=="__main__":
    grid_audit();branch_audit(); original_audit();raw_controls()
