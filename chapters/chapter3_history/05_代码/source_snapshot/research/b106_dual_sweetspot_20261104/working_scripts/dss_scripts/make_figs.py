"""双甜点分析的全部结果图（按论文图号分函数）。读 s1/s3/s4 的表，不重新计算。

  python make_figs.py                 # 全部
  python make_figs.py E2 D2 D3        # 指定
图宽 6.3 in（16 cm，A4 纵排正文宽）；字号 8 pt，最小 6.5 pt。输出 figs/<名>.png/.pdf。
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch

import dss_common as c
import importlib.util
_spec=importlib.util.spec_from_file_location('dss_front_geometry',c.PROJECT/'single_fracture/plot_results.py')
_geom=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=_geom;_spec.loader.exec_module(_geom)

W = 6.3
WP_VMAX_MM = .75  # Common to the representative, distribution-class and contrast galleries.
PCLS_ORDER = ["下偏", "上偏", "近井对称", "水平长条", "上下分离", "支撑不足"]
PCLS_COL = dict(zip(PCLS_ORDER, ["#c0392b", "#2a78d6", "#7f8c8d", "#e69f00", "#8e44ad", "#d0d3d6"]))


def T(name):
    return pd.read_csv(c.TAB / name, encoding="utf-8-sig")


def class_strip(ax, df, md_range, orient="v"):
    c.layer_background(ax, df, "ss_class", orient=orient, alpha=1.0, md_range=md_range)


def gs_bands(ax, df, orient="h", alpha=0.25):
    for r in df[df.ss_class.isin(c.GS_CLASSES)].itertuples():
        (ax.axhspan if orient == "h" else ax.axvspan)(r.top_MD_m, r.bot_MD_m, color=c.SS_COLORS["Ⅱ"], alpha=alpha,
                                                      lw=0, zorder=0)


def ss_legend(ax, loc="upper right", ncol=4):
    h = [Patch(fc=c.SS_COLORS[k], ec="#30343a", lw=0.3, label=f"{k}类") for k in ("Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ")]
    ax.legend(handles=h, loc=loc, ncol=ncol, frameon=False, handlelength=1.0, columnspacing=0.8)


# ------------------------------------------------------------------ 工程甜点 --------------
def fig_E0():
    """The six original shape representatives, with an unsaturated common width scale."""
    cases=[('u020','下T型'),('u041','上T型'),('u043','工字型'),
           ('u052','基础扩展（长条）'),('u062','工字型'),('u127','基础扩展（近圆）')]
    fig,axs=plt.subplots(3,2,figsize=(W,6.0),sharex=True,sharey=True,layout='compressed')
    maxima={}
    for i,(ax,(cid,label)) in enumerate(zip(axs.flat,cases)):
        P=c.load_proppant(cid);Z=c.zones(P);maxima[cid]=float(P['wp'].max()*1e3)
        assert maxima[cid]<=WP_VMAX_MM
        im=ax.pcolormesh(P['x'],P['u']-P['us'],np.ma.masked_where(~P['frac'],P['wp']*1e3),
                        shading='nearest',cmap='YlOrBr',vmin=0,vmax=WP_VMAX_MM,rasterized=True)
        seg=P['front'].copy();seg[:,[1,3]]-=P['us'];path=_geom.front_path(seg)
        clip=PathPatch(path,facecolor='none',edgecolor='none');ax.add_patch(clip);im.set_clip_path(clip)
        ax.add_patch(PathPatch(path,facecolor='none',edgecolor='#30343a',lw=.6,zorder=2))
        edge=ax.contour(P['x'],P['u']-P['us'],(Z==2).astype(float),[.5],colors='#b2182b',linewidths=.8,zorder=3)
        edge.set_clip_path(clip)
        ax.plot(P['xs'],0,'o',ms=3,mfc='white',mec='k',mew=.6,zorder=4)
        ax.set(xlim=(-60,60),ylim=(35,-35),aspect='equal',xticks=[-50,0,50],yticks=[-20,0,20])
        ax.set_title(f'({chr(97+i)}) {label}  {cid}',fontsize=7.5)
    for ax in axs[:,0]:ax.set_ylabel('相对注入深度 z / m')
    for ax in axs[-1]:ax.set_xlabel('水平位置 x / m')
    cb=fig.colorbar(im,ax=axs,orientation='horizontal',pad=.025,shrink=.86,aspect=45)
    cb.set_ticks(np.linspace(0,WP_VMAX_MM,6));cb.set_label('等效支撑宽度 $w_p$ / mm')
    c.savefig(fig,'E0_representative_support')
    (c.TAB/'support_gallery_color_audit.json').write_text(json.dumps({'maximum_mm':maxima,'color_min_mm':0,'color_max_mm':WP_VMAX_MM,'raw_values_unchanged':True},indent=2),encoding='utf-8')


def fig_E1():
    """支撑后形态图集：每类支撑后形态取有效支撑面积最接近该类中位数的一例。"""
    df, eng = c.layers(), T("eng_134.csv")
    picks = []
    for k in PCLS_ORDER:
        g = eng[eng.propped_class == k]
        if len(g):
            picks.append(g.iloc[(g.A_p_m2 - g.A_p_m2.median()).abs().argsort().iloc[0]])
    n = len(picks)
    if n == 0:
        return
    fields={r.case_id:c.load_proppant(r.case_id) for r in picks}
    wp_max=max(float(v['wp'].max()*1e3) for v in fields.values())
    assert wp_max<=WP_VMAX_MM
    wp_vmax=WP_VMAX_MM
    ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(W, 1.85 * nrow), squeeze=False, sharex=True,
                            layout='compressed')
    im = None
    for i, (ax, r) in enumerate(zip(axs.flat, picks)):
        try:
            P = fields[r.case_id]
        except FileNotFoundError:
            ax.text(0.5, 0.5, f"缺 {r.case_id} 支撑剂场", transform=ax.transAxes, ha="center"); continue
        md = c.to_MD(P["u"]); Z = c.zones(P)
        gs_bands(ax, df, "h", 0.35)
        W_ = np.ma.masked_where(~P["frac"], P["wp"] * 1e3)
        im = ax.pcolormesh(P["x"], md, W_, cmap="YlOrBr", vmin=0, vmax=wp_vmax, shading="nearest", zorder=1, rasterized=True)
        seg=P['front'].copy();seg[:,[1,3]]=c.to_MD(seg[:,[1,3]])
        path=_geom.front_path(seg)
        clip=PathPatch(path,facecolor='none',edgecolor='none');ax.add_patch(clip);im.set_clip_path(clip)
        ax.add_patch(PathPatch(path,facecolor='none',edgecolor='#30343a',lw=.6,zorder=2))
        edge=ax.contour(P["x"], md, (Z == 2).astype(float), [0.5], colors="#b2182b", linewidths=0.8, zorder=3)
        edge.set_clip_path(clip)
        ax.plot(P["xs"], c.to_MD(P["us"]), "o", ms=3, mfc="white", mec="k", mew=0.6, zorder=4)
        source_md=float(c.to_MD(P['us']))
        ax.set_ylim(source_md+35, source_md-35)
        ax.set_xlim(-55, 55)
        ax.set_aspect('equal')
        ax.set_title(f"({chr(97 + i)}) {r.propped_class}  {r.case_id}", fontsize=7.5)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("测深 MD/m")
    for ax in axs[-1]:
        ax.set_xlabel("缝长方向 x/m")
    if im is not None:
        cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02)
        cb.set_ticks(np.linspace(0,wp_vmax,6))
        cb.set_label("等效支撑宽度 $w_p$/mm")
    c.savefig(fig, "E1_propped_gallery")


def fig_E2():
    """工程甜点剖面：横轴为射孔测深。"""
    df, e = c.layers(), T("eng_134.csv").sort_values("inj_MD_m")
    rng = (e.inj_MD_m.min() - 3, e.inj_MD_m.max() + 3)
    fig, ax = plt.subplots(4, 1, figsize=(W, 6.6), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.8, 1.2, 0.9, 1.9], hspace=0.32))
    a = ax[0]
    class_strip(a, df, rng)
    xs, ys = np.column_stack([df.top_MD_m, df.bot_MD_m]).ravel(), np.repeat(df.sigma_h_MPa, 2)
    a.plot(xs, ys, color="k", lw=0.7)
    a.set_ylabel("$\\sigma_h$/MPa"); a.set_ylim(19, 30)
    h = [Patch(fc=c.SS_COLORS[k], ec="#30343a", lw=0.3, label=f"{k}类") for k in ("Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ")]
    a.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, frameon=False, handlelength=1.0)
    a.text(0.0, 1.04, "(a) 地质甜点类别与基础闭合应力", transform=a.transAxes)
    a = ax[1]
    x = e.inj_MD_m
    a.bar(x, e.A_p_m2, width=0.9, color=c.ZONE_COLORS["有效支撑"], label="有效支撑 $A_p$")
    a.bar(x, e.A_part_m2, width=0.9, bottom=e.A_p_m2, color=c.ZONE_COLORS["部分单层"], label="部分单层")
    a.plot(x, e.A_f_m2, color="#30343a", lw=0.8, label="产能网格面积 $A_{prod}$")
    a.set_ylabel("单侧面积/m²"); a.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    a.text(0.0, 1.03, "(b) 缝面积与导流分区面积", transform=a.transAxes)
    a = ax[2]
    a.plot(x, e.eta_p, color="#b2182b", lw=0.9, label="支撑效率 $\\eta_p=A_p/A_{prod}$")
    a.scatter(x, e.r_up, s=5, color="#2a78d6", label="射孔以上份额 $r_{up}$", zorder=3)
    a.axhline(0.5, color="#9aa1a9", lw=0.5, ls="--")
    a.set_ylim(0, 1); a.set_ylabel("比值"); a.legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    a.text(0.0, 1.03, "(c) 支撑效率与上下分配", transform=a.transAxes)
    a = ax[3]
    gs_bands(a, df, "h", 0.3)
    for r in e.itertuples():
        if pd.notna(r.top_p_MD_m):
            a.plot([r.inj_MD_m] * 2, [r.top_p_MD_m, r.bot_p_MD_m], color=PCLS_COL.get(r.propped_class, "k"), lw=1.0)
            a.plot(r.inj_MD_m, r.cen_p_MD_m, "o", ms=1.8, color="k")
    a.plot(rng, rng, color="#7d838a", lw=0.6, ls=(0, (3, 2)))
    a.set_ylim(rng[1] + 12, rng[0] - 12); a.set_ylabel("支撑区测深/m"); a.set_xlabel("射孔测深 MD/m")
    a.legend(handles=[Line2D([], [], color=PCLS_COL[k], lw=1.5, label=k) for k in PCLS_ORDER if k in set(e.propped_class)]
             + [Line2D([], [], color="#7d838a", ls="--", lw=0.6, label="1:1")],
             ncol=4, frameon=False, loc="lower left", fontsize=6.5)
    a.text(0.0, 1.02, "(d) 有效支撑区范围与形心", transform=a.transAxes)
    a.set_xlim(*rng)
    c.savefig(fig, "E2_engineering_profile")


def fig_E3():
    """Continuous differentiation: only six original fractures have curated shape labels."""
    e = T("eng_134.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(W,2.8),layout='constrained')
    classes=[k for k in PCLS_ORDER if k in set(e.propped_class)]
    for k in classes:
        s=e[e.propped_class==k]
        a.scatter(s.du_p_m,100*s.eta_p,s=12,color=PCLS_COL[k],label=f'{k}（{len(s)}）',edgecolor='white',lw=.2)
    a.axvline(0,color='.5',ls='--',lw=.6)
    a.set(xlabel='支撑形心偏移 / m',ylabel='有效支撑面积比 / %',title='(a) 位置与支撑效率')
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=6.2,ncol=5,loc='upper center',bbox_to_anchor=(.5,1.09))
    for i,k in enumerate(classes):
        s=e[e.propped_class==k].eta_p*100
        q=s.quantile([.25,.5,.75]).values
        b.errorbar(q[1],i,xerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt='o',color=PCLS_COL[k],capsize=3)
    b.set_yticks(range(len(classes)),classes)
    b.set(xlabel='有效支撑面积比 / %',title='(b) 中位数与四分位范围')
    c.savefig(fig,'E3_morphology_transition')
    return
    if "frac_class" not in e:
        print("E3：eng_134.csv 没有 frac_class 列（支撑剂 summary.csv 的 shape），跳过"); return
    tab = pd.crosstab(e.frac_class, e.propped_class).reindex(columns=[k for k in PCLS_ORDER if k in set(e.propped_class)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.45))
    im = a.imshow(tab.values, cmap="Reds", aspect="auto")
    for (i, j), v in np.ndenumerate(tab.values):
        if v:
            a.text(j, i, int(v), ha="center", va="center", color="white" if v > tab.values.max() / 2 else "k")
    a.set_xticks(range(tab.shape[1]), tab.columns, rotation=30, ha="right")
    a.set_yticks(range(tab.shape[0]), tab.index)
    a.set_xlabel("支撑后形态"); a.set_ylabel("压裂停泵形态")
    a.set_title("(a) 形态转移（例数）")
    g = e.groupby("propped_class").eta_p.describe().reindex(tab.columns)
    b.barh(range(len(g)), g["50%"], xerr=[g["50%"] - g["25%"], g["75%"] - g["50%"]], color=[PCLS_COL[k] for k in g.index],
           error_kw=dict(lw=0.6, capsize=2))
    b.set_yticks(range(len(g)), g.index); b.invert_yaxis()
    b.set_xlabel("支撑效率 $\\eta_p$（中位数，四分位）"); b.set_title("(b) 各支撑形态的 $\\eta_p$")
    c.savefig(fig, "E3_morphology_transition")


# ------------------------------------------------------------------ 地质甜点 --------------
def fig_G1():
    """产能地质甜点剖面（测深为纵轴）。"""
    df = c.layers()
    gp = T("geo_profile_used.csv")
    fit = json.loads((c.TAB / "geology_summary.json").read_text(encoding="utf-8"))
    G_th = fit["G_th_m3_per_m2"]
    c7 = df[df.K >= 41]
    rng = (c7.top_MD_m.min() - 2, c7.bot_MD_m.max() + 2)
    fig, ax = plt.subplots(1, 5, figsize=(W, 5.2), sharey=True,
                           gridspec_kw=dict(width_ratios=[0.45, 1, 1, 1, 1.6], wspace=0.28))
    class_strip(ax[0], c7, rng, orient="h"); ax[0].set_xticks([]); ax[0].set_xlabel("类别")
    ax[0].legend(handles=[Patch(facecolor=col,label=k) for k,col in c.SS_COLORS.items() if k in set(c7.ss_class)],
                 loc='lower center',ncol=1,fontsize=6,frameon=True,facecolor='white',
                 framealpha=.95,edgecolor='none',handlelength=.8,handletextpad=.4)
    st = lambda col: (np.repeat(c7[col].values, 2), np.column_stack([c7.top_MD_m, c7.bot_MD_m]).ravel())
    v, y = st("phi_pct"); ax[1].plot(v, y, color="#1f77b4", lw=0.8); ax[1].set_xlabel("φ/%")
    raw=pd.read_csv(c.PROD_CODE/'data/layer_table_K1_135.csv').set_index('K').reindex(c7.K)
    y=np.column_stack([c7.top_MD_m,c7.bot_MD_m]).ravel()
    ax[2].plot(np.repeat(raw.kh_mD.values,2),y,color='#30343a',lw=.8,label='$k_h$')
    ax[2].plot(np.repeat(c7.kh_mD.values,2),y,color='#c0392b',lw=.7,ls='--',label='$k_h k_{ro}$')
    ax[2].legend(frameon=False,fontsize=6.5,loc='lower left')
    ax[2].set_xscale("log"); ax[2].set_xlabel("$k$/mD")
    v, y = st("So_log"); ax[3].plot(v, y, color="#c0392b", lw=0.8); ax[3].set_xlabel("$S_o$"); ax[3].set_xlim(0, 0.8)
    a = ax[4]
    m = (gp.MD_m >= rng[0]) & (gp.MD_m <= rng[1])
    p0=c.OUT/'tables/geo_profile_G0.csv'
    if p0.exists():
        g0=pd.read_csv(p0);sel=g0.MD_m.between(*rng)
        a.plot(g0.g[sel],g0.MD_m[sel],color='#999999',lw=.7,ls='--',label='G0')
    a.plot(gp.g[m], gp.MD_m[m], color="#1b7a3e", lw=1.0,label='G1')
    a.legend(frameon=False,fontsize=6.5,loc='lower right')
    a.fill_betweenx(gp.MD_m[m], G_th, gp.g[m], where=gp.g[m] >= G_th, color="#1b7a3e", alpha=0.3, lw=0)
    a.axvline(G_th, color="#1b7a3e", lw=0.6, ls="--")
    a.set_xlabel("单位面积累产 g\n/(m³·m$^{-2}$)")
    a.text(G_th, rng[0] + 1, f" 阈值 {G_th:.3g}", color="#1b7a3e", fontsize=6.5, va="top")
    ax[0].set_ylim(rng[1], rng[0]); ax[0].set_ylabel("测深 MD/m")
    for k, t in enumerate(["(a)", "(b)", "(c)", "(d)", "(e)"]):
        ax[k].text(0.02, 1.01, t, transform=ax[k].transAxes, va="bottom")
    c.savefig(fig, "G1_geology_profile")


def fig_G2():
    """测井分类与产能地质甜点的一致性（按厚度）。"""
    df = c.layers()
    gp = T("geo_profile_used.csv")
    c7 = df[df.K >= 41].copy()
    c7["g"] = np.interp(c7.mid_MD_m, gp.MD_m, gp.g)
    c7["h"] = c7.bot_MD_m - c7.top_MD_m
    from s4_match_dual import weighted_quantile
    c7['g']=[float(np.trapezoid(np.interp(np.linspace(r.top_MD_m,r.bot_MD_m,25),gp.MD_m,gp.g),
                         np.linspace(r.top_MD_m,r.bot_MD_m,25))/(r.bot_MD_m-r.top_MD_m)) for r in c7.itertuples()]
    q = [weighted_quantile(c7.g.values,c7.h.values,v) for v in (1/3,2/3)]
    c7["g_cls"] = np.select([c7.g >= q[1], c7.g >= q[0]], ["高", "中"], "低")
    tab = c7.pivot_table(index="ss_class", columns="g_cls", values="h", aggfunc="sum", fill_value=0)
    tab = tab.reindex(index=["Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ"], columns=["高", "中", "低"]).fillna(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.35))
    a.imshow(tab.values, cmap="Greens", aspect="auto")
    for (i, j), v in np.ndenumerate(tab.values):
        a.text(j, i, f"{v:.1f}" if v else "0", ha="center", va="center", color="white" if v > tab.values.max() / 2 else "k")
    a.set_xticks(range(3), ["高", "中", "低"]); a.set_yticks(range(4), [f"{k}类" for k in tab.index])
    a.set_xlabel("产能地质甜点（g 三分位）"); a.set_ylabel("测井分类")
    a.set_title("(a) 一致性矩阵（层厚/m）")
    for k, col in c.SS_COLORS.items():
        s = c7[c7.ss_class == k]
        if len(s):
            b.scatter(s.phi_pct * s.So_log, s.g, s=10 + 2 * s.h, color=col, ec="#30343a", lw=0.3, label=f"{k}类")
    b.set_yscale("log"); b.set_xlabel("φ·$S_o$（%）"); b.set_ylabel("g/(m³·m$^{-2}$)")
    b.legend(frameon=False, ncol=2); b.set_title("(b) 静态品质与产能地质甜点")
    c.savefig(fig, "G2_class_consistency")


# ------------------------------------------------------------------ 双甜点 ----------------
def fig_D1():
    d = T("dual_134.csv"); fit = json.loads((c.TAB / "dual_fit.json").read_text(encoding="utf-8"))
    if "Np_actual_m3" not in d:
        print("D1：没有耦合产能结果，跳过"); return
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw=dict(wspace=0.32))
    for k in PCLS_ORDER:
        s = d[d.propped_class == k]
        if len(s):
            a.scatter(s.Np_hat_blocked_m3, s.Np_actual_m3, s=10, color=PCLS_COL[k], ec="#30343a", lw=0.3, label=k)
    lim = [d[["Np_hat_blocked_m3", "Np_actual_m3"]].min().min() * 0.7, d[["Np_hat_blocked_m3", "Np_actual_m3"]].max().max() * 1.4]
    for f, ls in ((1, "-"), (2, ":"), (0.5, ":")):
        a.plot(lim, np.array(lim) * f, color="#7d838a", lw=0.6, ls=ls)
    a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="叠合预测 $\\hat N$/m³", ylabel="三维耦合 $N_p$（30 d）/m³")
    bt = fit["beta"]
    a.text(0.03, 0.97, f"分块验证 ρ = {fit['blocked_validation']['spearman']:.2f}",
           transform=a.transAxes, va="top", fontsize=6.5)
    a.legend(frameon=False, fontsize=6.5, loc="lower right"); a.set_title("(a) 四项叠合分块预测")
    b.scatter(d.P_A_f, d.Np_infinite_m3, s=10, color="#30343a")
    lim2 = [d[["P_A_f", "Np_infinite_m3"]].min().min() * 0.7, d[["P_A_f", "Np_infinite_m3"]].max().max() * 1.4]
    b.plot(lim2, np.array(lim2) * fit["beta_infinite"], color="#c0392b", lw=0.7)
    b.set(xscale="log", yscale="log", xlabel="全缝面接触产能势 $P_f$/m³", ylabel="参照累产 $N_p^{\\infty}$/m³")
    b.text(0.03, 0.97, f"ρ = {fit['spearman_infinite']:.2f}，比例系数 {fit['beta_infinite']:.2f}", transform=b.transAxes,
           va="top", fontsize=6.5)
    b.set_title("(b) 足迹内参照导流")
    c.savefig(fig, "D1_overlap_validation")


def fig_D2():
    """双甜点匹配图版：工程轴 A_p × 地质轴 ḡ_c，色标为实际累产，虚线为等产能线。"""
    d = T("dual_134.csv"); fit = json.loads((c.TAB / "dual_fit.json").read_text(encoding="utf-8"))
    d = d[d.A_p_m2 > 0]
    fig, a = plt.subplots(figsize=(W, 3.8),layout='constrained')
    colv = d.Np_actual_m3 if "Np_actual_m3" in d else d.P_A_p
    norm = LogNorm(colv.min(), colv.max())
    gs = d.inj_class.isin(c.GS_CLASSES)
    sc = a.scatter(d.A_p_m2[gs], d.g_c[gs], c=colv[gs], cmap="viridis", norm=norm, s=22, marker="o", ec="k", lw=0.4)
    a.scatter(d.A_p_m2[~gs], d.g_c[~gs], c=colv[~gs], cmap="viridis", norm=norm, s=20, marker="^", ec="k", lw=0.4)
    flagged=d.open_channel_pressure_flag.astype(bool)
    a.scatter(d.A_p_m2[flagged],d.g_c[flagged],marker='x',s=36,color='#b71930',linewidths=1,zorder=6)
    a.set_xscale("log"); a.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    a.xaxis.set_major_locator(FixedLocator([300,325,350,375,400])); a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(NullFormatter())
    eth,gth=fit['E_th_m2'],fit['G_th_m3_per_m2']
    xl=(min(d.A_p_m2.min(),eth)*.94,max(d.A_p_m2.max(),eth)*1.06)
    yl=(min(d.g_c.min(),gth)*.65,max(d.g_c.max(),gth)*1.8)
    pl = fit.get("powerlaw")                          # 回归等产能线：ln N = a + b ln A_p + c ln ḡ_c
    X = np.geomspace(*xl, 100)
    if pl and abs(pl['c_geology'])>1e-6:
        for N in np.quantile(colv, [0.25, 0.5, 0.75, 0.95]):
            Y = np.exp((np.log(N) - pl["a"] - pl["b_engineering"] * np.log(X)) / pl["c_geology"])
            a.plot(X, Y, color="#7d838a", lw=0.6, ls=(0, (3, 2)))
            a.text(X[-1]*.995, Y[-1], f"{N:.3g}", fontsize=6.5, color="#5b6068", ha="right", va="center", clip_on=True)
    a.axvline(fit["E_th_m2"], color="#e69f00", lw=0.8); a.axhline(fit["G_th_m3_per_m2"], color="#1b7a3e", lw=0.8)
    a.set_xlim(xl); a.set_ylim(yl)
    for x,y,s,col in [(np.sqrt(eth*xl[1]),yl[1]/1.18,'双甜点','#c0392b'),
                      (np.sqrt(eth*xl[1]),yl[0]*1.18,'工程甜点','#b07900'),
                      (np.sqrt(eth*xl[0]),yl[1]/1.18,'接触地质甜点','#1b7a3e'),
                      (np.sqrt(eth*xl[0]),yl[0]*1.18,'双非','#5b6068')]:
        a.text(x,y,f'{s}（{int((d.dss_class==s).sum())}例）',ha='center',va='center',color=col,fontsize=7)
    a.set_xlabel("工程甜点：有效支撑面积 $A_p$/m²")
    a.set_ylabel("支撑区接触的地质供液能力 $\\bar g_c$/(m³·m$^{-2}$)")
    cb = fig.colorbar(sc, ax=a, pad=0.12); cb.set_label("三维耦合 $N_p$（30 d）/m³")
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="w", mec="k", label="射孔在Ⅰ/Ⅱ类层"),
                      Line2D([], [], marker="^", ls="", mfc="w", mec="k", label="射孔在其他层"),
                      Line2D([], [], color="#7d838a", ls="--", lw=0.6, label="回归等产能线"),
                      Line2D([], [], marker='x',ls='',color='#b71930',label='张开通道压力标记')],
             loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.5)
    c.savefig(fig, "D2_dual_sweetspot_chart")


def fig_D3():
    """选层剖面：地质、工程、匹配、产能四道，红色竖带为双甜点注入点。"""
    df, d = c.layers(), T("dual_134.csv").sort_values("inj_MD_m")
    fit = json.loads((c.TAB / "dual_fit.json").read_text(encoding="utf-8"))
    rng = (d.inj_MD_m.min() - 3, d.inj_MD_m.max() + 3)
    x = d.inj_MD_m
    fig, ax = plt.subplots(5, 1, figsize=(W, 6.8), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.35, 1, 1, 1, 1.3], hspace=0.34))
    class_strip(ax[0], df, rng); ax[0].set_yticks([])
    h = [Patch(fc=c.SS_COLORS[k], ec="#30343a", lw=0.3, label=f"{k}类") for k in ("Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ")]
    ax[0].legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, frameon=False, handlelength=1.0)
    ax[0].text(0.0, 1.08, "(a) 测井地质甜点类别", transform=ax[0].transAxes)
    dual = d[d.dss_class == "双甜点"]
    for a in ax[1:]:
        for xv in dual.inj_MD_m:
            a.axvspan(xv - 0.5, xv + 0.5, color="#c0392b", alpha=0.12, lw=0)
    a = ax[1]; a.plot(x, d.g_inj, color="#1b7a3e", lw=0.9); a.axhline(fit["G_th_m3_per_m2"], color="#1b7a3e", ls="--", lw=0.6)
    a.set_ylabel("$g_{inj}$\n/(m³·m$^{-2}$)"); a.set_yscale("log"); a.text(0.0, 1.03, "(b) 射孔处地质供液能力", transform=a.transAxes)
    a = ax[2]; a.plot(x, d.A_p_m2, color="#b2182b", lw=0.9); a.axhline(fit["E_th_m2"], color="#e69f00", ls="--", lw=0.6)
    a.set_ylabel("$A_p$/m²"); a.text(0.0, 1.03, "(c) 工程甜点：有效支撑面积", transform=a.transAxes)
    a = ax[3]; a.plot(x, d.M, color="#30343a", lw=0.9); a.axhline(1, color="#9aa1a9", ls="--", lw=0.6)
    a.set_yscale("log"); a.set_ylabel("M"); a.text(0.0, 1.03, "(d) 匹配系数 M = $\\bar g_c/g_{inj}$", transform=a.transAxes)
    a = ax[4]
    if "Np_actual_m3" in d:
        a.plot(x, d.Np_actual_m3, "o", ms=2.2, color="k", label="三维耦合 $N_p$")
        a.plot(x, d.Np_hat_blocked_m3, color="#c0392b", lw=0.8, label="分块预测 $\\hat N$")
        top = d.nlargest(10, "Np_actual_m3")
        a.plot(top.inj_MD_m, top.Np_actual_m3, "v", ms=4, mfc="none", mec="#c0392b", mew=.8, label="产能前10")
        a.set_yscale("log")
        a.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.5)
    a.set_ylabel("30 d累产/m³"); a.set_xlabel("射孔测深 MD/m")
    a.text(0.0, 1.03, "(e) 三维产能与分块预测", transform=a.transAxes)
    a.set_xlim(*rng)
    c.savefig(fig, "D3_selection_profile")


def fig_D4():
    s = T("selection_compare.csv")
    k = [col for col in s.columns if col.startswith("前")][0]
    fig,(a,b)=plt.subplots(1,2,figsize=(W,2.65),sharey=True,layout='constrained')
    cols = ["#9aa1a9", "#1b7a3e", "#e69f00",'#7463a3', "#c0392b",'#e8b4ae'][:len(s)]
    a.barh(range(len(s)), s[k], color=cols)
    for i, r in s.iterrows():
        a.text(r[k] + 0.15, i, f"{int(r[k])}", va="center", fontsize=7)
    display_labels = s["判据"].replace({
        "测井甜点（φ·So）": r"测井甜点（$\varphi S_o$）",
        "地质甜点 g_inj": r"地质甜点 $g_{inj}$",
        "工程甜点 A_p": r"工程甜点 $A_p$",
    })
    a.set_yticks(range(len(s)), display_labels); a.invert_yaxis()
    a.set_xlim(0,11);a.set_xlabel('实际前10重合数');a.set_title('(a) 选点重合')
    b.barh(range(len(s)),100*s.relative_regret,color=cols)
    for i,r in s.iterrows():b.text(100*r.relative_regret+.8,i,f'{100*r.relative_regret:.1f}',va='center',fontsize=6.5)
    b.set(xlabel='相对实际前10名的平均累产差距 / %',xlim=(0,max(15,110*s.relative_regret.max()+4)),title='(b) 所选10点的平均产量差距')
    c.savefig(fig, "D4_selection_compare")


def fig_X1(batches: list[tuple[str, str]]):
    """扩展算例：同一注入点在不同应力差缩放 λ（或地质情景）下在双甜点图版上的移动。
    batches = [(标签, dual_134.csv 路径), ...]，按顺序连线。"""
    fig, a = plt.subplots(figsize=(W * 0.7, 3.4))
    dd = [(lab, pd.read_csv(p, encoding="utf-8-sig").set_index("case_id")) for lab, p in batches]
    common = set.intersection(*[set(d.index) for _, d in dd])
    for cid in sorted(common):
        xs = [d.loc[cid, "A_p_m2"] for _, d in dd]; ys = [d.loc[cid, "g_c"] for _, d in dd]
        a.plot(xs, ys, color="#9aa1a9", lw=0.6)
    for (lab, d), mk in zip(dd, "o^sDv"):
        s = d.loc[sorted(common)]
        a.scatter(s.A_p_m2, s.g_c, marker=mk, s=18, ec="k", lw=0.4, label=lab, zorder=3)
    a.set(xscale="log", yscale="log", xlabel="$A_p$/m²", ylabel="$\\bar g_c$/(m³·m$^{-2}$)")
    a.legend(frameon=False, fontsize=6.5)
    c.savefig(fig, "X1_dual_shift")


ALL = {"E0": fig_E0, "E1": fig_E1, "E2": fig_E2, "E3": fig_E3, "G1": fig_G1, "G2": fig_G2,
       "D1": fig_D1, "D2": fig_D2, "D3": fig_D3, "D4": fig_D4}

if __name__ == "__main__":
    c.setup_style(8)
    for k in (sys.argv[1:] or ALL):
        print("绘制", k); ALL[k]()
