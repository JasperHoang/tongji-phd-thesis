"""Export reproducible PNG/PDF/SVG scientific figures from actual results only."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"图件"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
    "font.size":9,"axes.labelsize":9,"axes.titlesize":10,"legend.fontsize":8,"axes.spines.top":False,
    "axes.spines.right":False,"axes.unicode_minus":False,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
COLORS={"zero":"#2674A6","layered":"#C45D28"}

def hydraulic_directory(case_id):
    registry=ROOT/"pilot_results_registry.json"
    mapping=json.loads(registry.read_text("utf-8")) if registry.exists() else {}
    return Path(mapping.get(case_id,str(ROOT/"runs"/case_id)))


def save(fig,name):
    OUT.mkdir(exist_ok=True)
    for suffix in ("png","pdf","svg"):
        fig.savefig(OUT/(name+"."+suffix),dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def diagnostic():
    fig,ax=plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    for folder,label,color in (("u020_layered_smoke","原1 Pa数值下界",COLORS["zero"]),("u020_layered_pifloor_smoke","逐层孔压约束",COLORS["layered"])):
        directory=ROOT/"runs"/folder
        rows=json.loads((directory/"accepted_history/index.json").read_text("utf-8"))["steps"]
        ax[0].plot([r["time_s"] for r in rows],[r["min_pf_minus_pi_pa"]/1e6 for r in rows],label=label,color=color,lw=1.4)
        hist=list(csv.DictReader((directory/"history.csv").open(encoding="utf-8-sig")))
        ax[1].plot([float(r["time_s"]) for r in hist],[float(r["volume_m3"]) for r in hist],color=color,lw=1.4,label=label+"：缝体积")
        ax[1].plot([float(r["time_s"]) for r in hist],[float(r["leakoff_m3"]) for r in hist],color=color,lw=1.1,ls="--",label=label+"：累计滤失")
    ax[0].axhline(0,color="0.3",lw=.7,ls="--")
    ax[0].set(xlabel="模拟时刻 (s)",ylabel="活动单元最小 $p_f-p_i$ (MPa)",title="(a) 压力可接受性")
    ax[1].set(xlabel="模拟时刻 (s)",ylabel="体积 (m³)",title="(b) 流体去向")
    for a in ax:
        a.legend(frameon=False,loc="best");a.grid(alpha=.15)
    fig.suptitle("u020 分层滤失短时诊断（3 s，非正式120 s结果）",fontsize=11)
    save(fig,"先导诊断_压力约束与流体收支_3s")


def final_hydraulics():
    cases=["u020","u052","u072"]
    fields={}
    for case in cases:
        for scenario in ("zero","layered"):
            directory=hydraulic_directory(f"{case}_{scenario}_pi")
            cert=json.loads((directory/"hydraulic_acceptance.json").read_text("utf-8"))
            if not cert["passed"] or cert["time_s"]!=120:
                raise ValueError("Figure requires six accepted 120-s cases")
            with np.load(directory/"state_00120.000s.npz",allow_pickle=False) as z:
                fields[case,scenario]={k:z[k] for k in z.files}
    vmax=max(float(z["aperture_m"].max()*1e3) for z in fields.values())
    fig,axes=plt.subplots(2,3,figsize=(10,6.5),sharex=True,sharey=True,layout="constrained")
    ymax=xmax=0.
    for row,scenario in enumerate(("zero","layered")):
        for col,case in enumerate(cases):
            z=fields[case,scenario];nx,ny=int(z["nx"]),int(z["ny"]);active=z["active"].reshape(ny,nx)
            xx=z["x_m"].reshape(ny,nx);yy=z["depth_m"].reshape(ny,nx)-float(z["source_actual_depth_m"])
            im=axes[row,col].pcolormesh(xx,yy,np.ma.masked_where(~active,z["aperture_m"].reshape(ny,nx)*1e3),shading="nearest",cmap="viridis",vmin=0,vmax=vmax,rasterized=True)
            front=z["front_segments_m"].reshape(-1,2,2).copy();front[:,:,1]-=float(z["source_actual_depth_m"])
            axes[row,col].add_collection(LineCollection(front,colors="0.25",linewidths=.5))
            axes[row,col].plot(0,0,"*",color="black",ms=5)
            axes[row,col].set_title(case+" · "+("无滤失" if scenario=="zero" else "逐层滤失"))
            xmax=max(xmax,float(np.max(np.abs(xx[active]))));ymax=max(ymax,float(np.max(np.abs(yy[active]))))
    for row in range(2):
        for col in range(3):
            axes[row,col].set_xlim(-xmax-2,xmax+2);axes[row,col].set_ylim(ymax+2,-ymax-2);axes[row,col].set_aspect("equal")
            if row==1:axes[row,col].set_xlabel("水平距离 (m)")
            if col==0:axes[row,col].set_ylabel("相对射孔深度 (m)")
    fig.colorbar(im,ax=axes,label="裂缝开度 (mm)",shrink=.75,pad=.02)
    save(fig,"压裂形态_120s_三位置对照")
    fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
    for ax,case in zip(axes,cases):
        for scenario in ("zero","layered"):
            rows=list(csv.DictReader((hydraulic_directory(f"{case}_{scenario}_pi")/"history.csv").open(encoding="utf-8-sig")))
            t=[float(r["time_s"]) for r in rows]
            label="无滤失" if scenario=="zero" else "逐层滤失"
            ax.plot(t,[float(r["volume_m3"]) for r in rows],color=COLORS[scenario],label=label+"：缝体积")
            if scenario=="layered":ax.plot(t,[float(r["leakoff_m3"]) for r in rows],color=COLORS[scenario],ls="--",label="逐层滤失：累计滤失")
        ax.set(title=case,xlabel="模拟时刻 (s)",ylabel="体积 (m³)");ax.grid(alpha=.15)
    axes[0].legend(frameon=False)
    save(fig,"流体收支_120s_三位置对照")


def downstream_fields():
    cases=["u020","u052","u072"]
    for field,title,cmap,logarithmic in (("wp_m","支撑层厚度 (mm)","YlOrBr",False),("C_init_um2cm","初始导流能力 (μm²·cm)","viridis",True)):
        values={}
        for case in cases:
            for scenario in ("zero","layered"):
                with np.load(ROOT/"predictions"/f"{case}_{scenario}_pi_initial_fields.npz",allow_pickle=False) as z:
                    values[case,scenario]={k:z[k] for k in z.files}
        allval=np.concatenate([z[field] for z in values.values()])*(1e3 if field=="wp_m" else 1.)
        norm=LogNorm(max(float(allval.min()),1e-7),float(allval.max())) if logarithmic else plt.Normalize(0,float(allval.max()))
        fig,axes=plt.subplots(2,3,figsize=(10,6.5),sharex=True,sharey=True,layout="constrained")
        for r,scenario in enumerate(("zero","layered")):
            for c,case in enumerate(cases):
                z=values[case,scenario];nrows,ncols=int(z["row"].max()+1),int(z["col"].max()+1)
                grid=np.full((nrows,ncols),np.nan);grid[z["row"],z["col"]]=z[field]*(1e3 if field=="wp_m" else 1.)
                hx,hz=float(z["hx_m"]),float(z["hz_m"])
                x0=float(z["x_m"][0]-z["col"][0]*hx);u0=float(z["u_m"][0]-z["row"][0]*hz)-float(case[1:])
                im=axes[r,c].pcolormesh(x0+np.arange(ncols)*hx,u0+np.arange(nrows)*hz,grid,shading="nearest",cmap=cmap,norm=norm,rasterized=True)
                axes[r,c].plot(0,0,"*",color="black",ms=5);axes[r,c].set_title(case+" · "+("无滤失" if scenario=="zero" else "逐层滤失"))
                axes[r,c].set_aspect("equal")
                if r==1:axes[r,c].set_xlabel("水平距离 (m)")
                if c==0:axes[r,c].set_ylabel("相对射孔深度 (m)")
        axes[0,0].invert_yaxis()
        fig.colorbar(im,ax=axes,label=title,shrink=.75,pad=.02)
        save(fig,"支撑层分布_120s" if field=="wp_m" else "初始导流能力_120s")


def productivity_figures():
    """Use completed paired production runs; preserve incomplete-case identity."""
    frozen=json.loads((ROOT/"predictions/prediction_freeze.json").read_text("utf-8"))
    cases=[r["case_id"] for r in frozen["cases"]]
    runs={}
    for path in (ROOT/"productivity").glob("*/summary.json"):
        value=json.loads(path.read_text("utf-8"))
        key=(value["case_id"],value["config"]["mode"])
        if key[0] in cases:
            ts=list(csv.DictReader((path.parent/"timeseries.csv").open(encoding="utf-8-sig")))
            runs[key]=(value,ts,path.parent)
    paired=[case for case in cases if all((case,m) in runs for m in ("actual","infinite"))]
    if not paired:raise ValueError("No completed actual/infinite productivity pair")
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    palette=plt.get_cmap("tab10")
    for i,case in enumerate(paired):
        color=palette(i)
        label=case.split('_')[0]+(" · 分层滤失" if '_layered_' in case else " · 无滤失")
        actual,at,_=runs[case,"actual"];infinite,it,_=runs[case,"infinite"]
        axes[0].plot([float(v["t_day"]) for v in at],[float(v["Np_sc_m3"]) for v in at],color=color,label=label)
        axes[1].plot([float(v["t_day"]) for v in at],[float(v["q_sc_m3d"]) for v in at],color=color,label=label)
        reports=actual["report"];days=sorted((float(k.rstrip('d')),k) for k in reports)
        axes[2].plot([d for d,k in days],[reports[k]["Np_sc_m3"]/infinite["report"][k]["Np_sc_m3"] for d,k in days],color=color,marker='o',ms=3,label=label)
    axes[0].set(xlabel="生产时间 (d)",ylabel="地面累计产油量 (m³)",title="(a) 实际导流模型")
    axes[1].set(xlabel="生产时间 (d)",ylabel="地面产油速率 (m³/d)",title="(b) 产油速率",yscale="log")
    axes[2].set(xlabel="生产时间 (d)",ylabel="$N_p$（实际）/$N_p$（无限导流）",title="(c) 导流限制的累计影响")
    for ax in axes:ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=7)
    fig.suptitle("120 s压裂输入对应的30 d单相产能试算",fontsize=11)
    save(fig,"产能曲线_30d_已完成先导")
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout="constrained")
    pred={r["case_id"]:r for r in frozen["cases"]}
    for i,case in enumerate(paired):
        label=case.split('_')[0]+(" 分层" if '_layered_' in case else " 无滤失")
        val=runs[case,"actual"][0]["report"]["30d"]["Np_sc_m3"]
        for ax,field in zip(axes,("P_C_m3","P_p_m3")):
            ax.scatter(pred[case][field],val,color=palette(i),s=24)
            ax.annotate(label,(pred[case][field],val),xytext=(4,4),textcoords='offset points',fontsize=7)
    axes[0].set(xlabel="预先冻结的 $P_C$ (m³)",ylabel="30 d累计产油量 (m³)",title="(a) 连续导流权重")
    axes[1].set(xlabel="预先冻结的 $P_p$ (m³)",ylabel="30 d累计产油量 (m³)",title="(b) 二值支撑面积权重")
    for ax in axes:ax.margins(.2);ax.grid(alpha=.15)
    fig.suptitle("先导样本诊断；不代表134位置的正式排序验证",fontsize=10)
    save(fig,"预测指标与产能_先导诊断")
    (OUT/"产能图数据范围.json").write_text(json.dumps({"included_cases":paired,"frozen_cohort":cases,
        "omitted_incomplete_pairs":[c for c in cases if c not in paired],"no_missing_result_interpolated":True},ensure_ascii=False,indent=2),"utf-8")


def completed_case_fields(case_id):
    sys.path.insert(0,str(ROOT/"code/productivity"))
    from case_input import load_case
    from config import Config
    from layer_props import load_layer_table
    from model import build_model
    case=load_case(case_id,1,ROOT/"transport")
    cfg=Config();built=build_model(case,load_layer_table(cfg),cfg)
    C=np.full(case.fracture.shape,np.nan);C[case.fracture]=built.model.fmap.C(built.model.sig0)/1e-14
    arrays=[np.where(case.fracture,case.width*1e3,np.nan),np.where(case.fracture,case.w_p*1e3,np.nan),C]
    titles=["(a) 120 s裂缝开度","(b) 支撑层厚度","(c) 生产初始导流能力"]
    labels=["开度 (mm)","支撑层厚度 (mm)","导流能力 (μm²·cm)"]
    cmaps=["viridis","YlOrBr","viridis"]
    rr,cc=np.nonzero(case.fracture)
    extent_x=(case.x[cc].min()-2,case.x[cc].max()+2)
    extent_y=(case.u[rr].max()-case.source_u+2,case.u[rr].min()-case.source_u-2)
    fig,axes=plt.subplots(1,3,figsize=(11,3.0),sharex=True,sharey=True,layout="constrained")
    for i,(ax,values) in enumerate(zip(axes,arrays)):
        norm=LogNorm(float(np.nanmin(values)),float(np.nanmax(values))) if i==2 else plt.Normalize(0,float(np.nanmax(values)))
        im=ax.pcolormesh(case.x-case.source_x,case.u-case.source_u,values,shading="nearest",cmap=cmaps[i],norm=norm,rasterized=True)
        ax.plot(0,0,'*',color='black',ms=6);ax.set(xlabel="水平距离 (m)",title=titles[i],xlim=extent_x,ylim=extent_y)
        ax.set_aspect('equal');fig.colorbar(im,ax=ax,orientation='horizontal',label=labels[i],shrink=.85,pad=.10)
    axes[0].set_ylabel("相对射孔深度 (m)")
    scenario="无滤失对照" if '_zero_' in case_id else "分层滤失候选"
    fig.suptitle(case_id.split('_')[0]+" · "+scenario+" · 已完成的120 s先导算例",fontsize=11)
    save(fig,case_id+"_120s_裂缝支撑导流")
    (OUT/(case_id+"_图件来源.json")).write_text(json.dumps({"hydraulic_snapshot_sha256":case.snapshot_sha256,
        "proppant_sha256":case.proppant_sha256,"C_definition":"Initial stress-dependent spatial conductivity on the full hydraulic footprint; A_p does not trim contact area",
        "scope":"Completed pilot case only; not a 134-case result or new field-calibrated prediction"},ensure_ascii=False,indent=2),"utf-8")


def pilot_progress():
    source=ROOT/"运行记录/主先导进度与收支.json"
    data=json.loads(source.read_text("utf-8"));rows=data["cases"]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True,layout="constrained")
    y=np.arange(len(rows))
    labels=[r["canonical_case"].split('_')[0]+(" · 无滤失" if '_zero_' in r["canonical_case"] else " · 分层滤失") for r in rows]
    for j,r in enumerate(rows):
        color="#16806A" if r["complete_120s"] else "#8B9199"
        axes[0].barh(j,r["last_accepted_time_s"],height=.6,color=color)
        axes[0].text(r["last_accepted_time_s"]+1,j,f'{r["last_accepted_time_s"]:.2f} s',va='center',fontsize=8)
    axes[0].axvline(120,color="0.25",ls="--",lw=.8)
    axes[0].set(xlabel="最后接受时刻 (s)",xlim=(0,145),title="(a) 2例达到120 s，4例提前停止")
    volume=np.array([r["fracture_volume_m3"] for r in rows]);leak=np.array([r["leakoff_m3"] for r in rows])
    axes[1].barh(y,volume,height=.6,label="缝内流体体积",color=COLORS["zero"])
    axes[1].barh(y,leak,left=volume,height=.6,label="累计滤失体积",color=COLORS["layered"])
    axes[1].plot([r["total_input_including_seed_m3"] for r in rows],y,'|',ms=12,color="black",label="含种子总输入")
    axes[1].set(xlabel="各自停止时刻的体积 (m³)",title="(b) 仅展示各自已接受历史的收支",xlim=(0,2.7))
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis()
    axes[1].legend(frameon=False,fontsize=8,loc='lower right')
    for ax in axes:ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle("主先导数值诊断；不同终止时刻不可用于比较120 s滤失效果",fontsize=10)
    save(fig,"主先导进度与流体收支_诊断")
    (OUT/"主先导进度与流体收支_数据来源.json").write_text(json.dumps({
        "source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "case_order":[r["canonical_case"] for r in rows],"failed_trials_excluded":True,
        "common_120s_leakoff_comparison_available":False},ensure_ascii=False,indent=2),"utf-8")


def production_fields():
    verification=json.loads((ROOT/"productivity/paired_verification.json").read_text("utf-8"))
    if not verification["passed"]:raise ValueError("Verified completed production is required")
    sys.path.insert(0,str(ROOT/"code/productivity"))
    from case_input import load_case,MD_ORIGIN_M,MD_SCALE
    cases=[r["case_id"] for r in verification["pairs"]]
    fig,axes=plt.subplots(len(cases),2,figsize=(10.5,3.0*len(cases)),squeeze=False,layout="constrained")
    origins={}
    for j,name in enumerate(cases):
        folder=ROOT/"productivity"/(name+"_s1_actual")
        summary=json.loads((folder/"summary.json").read_text("utf-8"))
        case=load_case(name,1,ROOT/"transport")
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            field={k:data[k] for k in data.files}
        k30=int(np.flatnonzero(np.isclose(field["snap_days"],30.))[0])
        dfrac=np.full(case.fracture.shape,np.nan)
        dfrac[field["pl3d_row"],field["pl3d_col"]]=field["D_frac_Pa"][k30]/1e6
        axes[j,0].pcolormesh(case.x-case.source_x,case.u-case.source_u,dfrac,shading="nearest",cmap="viridis",vmin=0,vmax=3,rasterized=True)
        grid=summary["model"]["grid"];c0=grid["core_cols_pl3d"][0]
        first_core=c0+grid["ix0"]
        xleft=case.x[c0]-.5*(case.x[1]-case.x[0])-field["dx"][:first_core].sum()
        xe=xleft+np.r_[0.,np.cumsum(field["dx"])]-case.source_x
        ue=(np.r_[field["md_top"],field["md_bot"][-1]]-MD_ORIGIN_M)/MD_SCALE-case.source_u
        im=axes[j,1].pcolormesh(xe,ue,field["D_matrix_y0_Pa"]/1e6,shading="flat",cmap="viridis",vmin=0,vmax=3,rasterized=True)
        rr,cc=np.nonzero(case.fracture)
        xlim=(case.x[cc].min()-case.source_x-12,case.x[cc].max()-case.source_x+12)
        ylim=(case.u[rr].max()-case.source_u+12,case.u[rr].min()-case.source_u-12)
        for k,ax in enumerate(axes[j]):
            ax.plot(0,0,'*',color='white',mec='black',mew=.5,ms=6)
            ax.set(xlim=xlim,ylim=ylim,xlabel="水平距离 (m)",ylabel="相对射孔深度 (m)",
                   title=name.split('_')[0]+(" · 裂缝内" if k==0 else " · 紧邻裂缝的基质剖面"))
            ax.set_aspect('equal')
        origins[name]={"fields_sha256":hashlib.sha256((folder/"fields.npz").read_bytes()).hexdigest(),
                       "summary_sha256":hashlib.sha256((folder/"summary.json").read_bytes()).hexdigest(),
                       "plot_window_x_m":xlim,"plot_window_relative_depth_m":ylim,"full_domain_m":grid["domain_m"],
                       "matrix_slice_normal_center_m":float(field["dy"][0]/2)}
    fig.colorbar(im,ax=axes,label="30 d压降 (MPa)",orientation='horizontal',shrink=.55,pad=.035)
    fig.suptitle("实际导流模型的30 d压力场（局部显示窗口，计算域未按图幅裁截）",fontsize=11)
    save(fig,"压力场_30d_已完成先导")

    colors={"砂质层":"#D59D42","泥质层":"#737C87","C73底部":"#856AA2"}
    fig,axes=plt.subplots(len(cases),3,figsize=(10.5,3.6*len(cases)),squeeze=False,layout="constrained")
    for j,name in enumerate(cases):
        path=ROOT/"productivity"/(name+"_s1_actual")/"layers.csv"
        allrows=list(csv.DictReader(path.open(encoding="utf-8-sig")))
        rows=[r for r in allrows if r["top_MD_m"] and (float(r["contact_m2"])>0 or float(r["inflow_share"])>1e-4)]
        if not rows:raise ValueError("No finite-depth layer contribution rows")
        top=np.array([float(r["top_MD_m"]) for r in rows]);bottom=np.array([float(r["bot_MD_m"]) for r in rows])
        mids=(top+bottom)/2
        for k,(key,label) in enumerate((("contact_m2","完整缝面接触面积 (m²)"),("有效支撑_m2","有效支撑面积 (m²)"),("inflow_sc_m3","基质→裂缝累计净交换量 (地面m³)"))):
            vals=[float(r[key]) for r in rows]
            barcolors=[colors.get(r["class"].replace("（层表外复制）",""),"#AAAAAA") for r in rows]
            axes[j,k].barh(mids,vals,height=(bottom-top)*.83,color=barcolors)
            axes[j,k].set(xlabel=label,ylim=(bottom.max()+1,top.min()-1),title=name.split('_')[0],ylabel="测深 (m)" if k==0 else "")
            axes[j,k].grid(axis='x',alpha=.15);axes[j,k].set_axisbelow(True)
        origins[name]["layers_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        origins[name]["displayed_layer_ids"]=[int(r["K"]) for r in rows]
        origins[name]["omitted_layer_exchange_share"]=sum(float(r["inflow_share"]) for r in allrows if r not in rows)
    axes[0,0].legend(handles=[Patch(facecolor=c,label=n) for n,c in colors.items()],frameon=False,fontsize=7,loc='best')
    fig.suptitle("30 d分层接触、支撑与净交换；净交换量不作井口产量的独立归因",fontsize=11)
    save(fig,"分层接触支撑与交换_30d_先导")
    (OUT/"压力与分层图来源.json").write_text(json.dumps({"cases":origins,
        "lithology_groups":"Inherited porosity-based sand/mud parameter groups, not independent lithological identification",
        "exchange_definition":"Cumulative matrix-to-fracture exchange, doubled from half domain and divided by Bo; not independent wellhead-production attribution",
        "case_scope":"Two successful zero-leakoff pilots; no completed layered/zero common120s comparison"},ensure_ascii=False,indent=2),"utf-8")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--diagnostic",action="store_true");parser.add_argument("--hydraulic",action="store_true");parser.add_argument("--downstream",action="store_true");parser.add_argument("--productivity",action="store_true");parser.add_argument("--production-fields",action="store_true");parser.add_argument("--progress",action="store_true");parser.add_argument("--case");args=parser.parse_args()
    if args.diagnostic:diagnostic()
    if args.hydraulic:final_hydraulics()
    if args.downstream:downstream_fields()
    if args.productivity:productivity_figures()
    if args.progress:pilot_progress()
    if args.production_fields:production_fields()
    if args.case:completed_case_fields(args.case)


if __name__=="__main__":main()
