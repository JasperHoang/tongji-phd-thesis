"""Stress-contrast and geological-scenario figures from completed experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import task_env
task_env.setup()
import dss_common as c
c.setup_style(8)
TAB=c.TAB;IDS=['u020','u041','u043','u052','u062','u127']
COLORS=['#2677b5','#e18432','#ab4152','#347a5b','#8461a0','#666666']
def contrast_morphology():
    from matplotlib.patches import PathPatch
    from make_figs import _geom,WP_VMAX_MM
    layers=c.layers();values=[1.,0.,-1.];fields={}
    for cid in IDS:
        for lam in values:
            fields[cid,lam]=c.load_proppant(cid,1,task_env.ROOT/'outputs/contrast/proppant'/f'{cid}_lambda{lam:+.1f}')
    assert max(np.nanmax(v['wp'])*1e3 for v in fields.values())<=WP_VMAX_MM
    vmax=WP_VMAX_MM
    fig,axes=plt.subplots(6,3,figsize=(6.3,8.6),sharex=True,sharey=True,layout='compressed')
    for i,cid in enumerate(IDS):
        for j,lam in enumerate(values):
            ax=axes[i,j];P=fields[cid,lam];us=P['us'];Z=c.zones(P)
            for r in layers[layers.ss_class.isin(c.GS_CLASSES)].itertuples():
                ax.axhspan(float(c.to_u(r.top_MD_m))-us,float(c.to_u(r.bot_MD_m))-us,color='#58b06f',alpha=.18,lw=0,zorder=0)
            im=ax.pcolormesh(P['x'],P['u']-us,np.ma.masked_where(~P['frac'],P['wp']*1e3),cmap='YlOrBr',vmin=0,vmax=vmax,shading='nearest',rasterized=True,zorder=1)
            seg=P['front'].copy();seg[:,[1,3]]-=us;path=_geom.front_path(seg)
            clip=PathPatch(path,facecolor='none',edgecolor='none');ax.add_patch(clip);im.set_clip_path(clip)
            ax.add_patch(PathPatch(path,facecolor='none',edgecolor='#222',lw=.5,zorder=2))
            if (Z==2).any():
                edge=ax.contour(P['x'],P['u']-us,(Z==2).astype(float),[.5],colors='#b2182b',linewidths=.6,zorder=3)
                edge.set_clip_path(clip)
            ax.plot(P['xs'],0,'o',mfc='white',mec='#222',mew=.5,ms=2.5,zorder=4)
            ax.set(xlim=(-60,60),ylim=(45,-45),aspect='equal',xticks=[-50,0,50],yticks=[-40,0,40])
            ax.tick_params(labelsize=8)
            if i==0:ax.set_title(f'λ = {lam:g}',fontsize=9)
            if j==0:ax.set_ylabel(cid+'\nz / m',fontsize=8)
            history=json.loads((task_env.ROOT/'outputs/contrast/pl3d'/f'{cid}_lambda{lam:+.1f}'/'accepted_pressure.json').read_text('utf-8'))
            last=history[-1]
            assert abs(last['time_s']-90)<1e-7
            if last['negative_fluid_cells']>0 or last['max_abs_net_MPa']>100:
                ax.text(.94,.94,'*',transform=ax.transAxes,va='top',ha='right',color='#9c2130',fontsize=9)
    for ax in axes[-1]:ax.set_xlabel('水平位置 x / m',fontsize=8)
    cb=fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.65,pad=.025,aspect=45)
    cb.set_label('等效支撑宽度 / mm');cb.set_ticks(np.linspace(0,vmax,4))
    c.savefig(fig,'X0_contrast_morphology')

def contrast():
    contrast_morphology()
    d=pd.read_csv(TAB/'contrast_30.csv');fit=json.loads((TAB/'dual_fit.json').read_text('utf-8'))
    fig=plt.figure(figsize=(6.3,5.7),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.25,1])
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);e=fig.add_subplot(gs[1,1])
    cm=plt.get_cmap('coolwarm');norm=Normalize(-1,1)
    for j,cid in enumerate(IDS):
        s=d[d.case_id==cid].sort_values('lambda_value');valid=s.A_p_m2>0
        a.plot(s.loc[valid,'A_p_m2'],s.loc[valid,'g_c'],color='#aaa',lw=.7,zorder=1)
        a.scatter(s.loc[valid,'A_p_m2'],s.loc[valid,'g_c'],c=s.loc[valid,'lambda_value'],cmap=cm,norm=norm,marker=['o','^','s','D','v','P'][j],s=25,ec='#222',lw=.4,zorder=3)
        baseline=s[s.lambda_value==1].iloc[0]
        if baseline.A_p_m2>0:a.annotate(cid,(baseline.A_p_m2,baseline.g_c),xytext=(3,3),textcoords='offset points',fontsize=6)
        b.plot(s.lambda_value,s.M,'-o',color=COLORS[j],ms=3,label=cid)
        e.plot(s.lambda_value,s.Np_actual_m3,'-o',color=COLORS[j],ms=3,label=cid)
    a.axvline(fit['E_th_m2'],color='#d78a23',lw=.7,ls='--');a.axhline(fit['G_th_m3_per_m2'],color='#3b8c63',lw=.7,ls='--')
    a.set(xlabel='有效支撑面积 / m²',ylabel='接触地质供液能力 / (m³·m$^{-2}$)',yscale='log',title='(a) 固定主批次阈值下的匹配移动')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),ax=a,pad=.02);cb.set_label('应力差缩放 λ');cb.set_ticks([-1,-.5,0,.5,1])
    b.set(xlabel='应力差缩放 λ',ylabel='匹配系数 M',yscale='log',title='(b) 支撑区与注入点的供液比')
    b.axhline(1,color='#aaa',lw=.6,ls='--');e.set(xlabel='应力差缩放 λ',ylabel='30 d累产 / m³',title='(c) 有限导流实际产量')
    for ax in [b,e]:ax.set_xticks([-1,-.5,0,.5,1])
    b.legend(ncol=2,fontsize=6.4,loc='best',frameon=False)
    c.savefig(fig,'X1_contrast_shift')
def scenarios():
    d=pd.read_csv(TAB/'scenario_18.csv');fig,(a,b)=plt.subplots(1,2,figsize=(6.3,3.5),layout='constrained')
    labels={'G1':'原始G1','G1_S1':'S1重排','G1_S2':'S2流动均值'};co=['#555555','#b44b4b','#327a63']
    for cid in IDS:
        s=d[d.case_id==cid].set_index('scenario').reindex(labels)
        a.plot(s.A_p_m2,s.g_c,color='#aaa',lw=.6)
    for j,name in enumerate(labels):
        s=d[d.scenario==name].set_index('case_id').reindex(IDS)
        a.scatter(s.A_p_m2,s.g_c,c=co[j],marker=['o','^','s'][j],label=labels[name],s=22,ec='white',lw=.4)
        b.bar(np.arange(6)+(j-1)*.24,s.Np_actual_m3,width=.23,color=co[j],label=labels[name])
    a.set(xlabel='有效支撑面积 / m²',ylabel='接触地质供液能力 / (m³·m$^{-2}$)',yscale='log',title='(a) 固定工程形态的接触变化')
    a.legend(frameon=False,fontsize=6.5,loc='best')
    b.set(xticks=np.arange(6),xticklabels=IDS,ylabel='30 d累产 / m³',title='(b) 地质配置与实际产量');b.tick_params(axis='x',labelrotation=50)
    c.savefig(fig,'X2_geology_scenarios')
def cu():
    d=pd.read_csv(TAB/'Cu0_sensitivity.csv');fig,(a,b)=plt.subplots(1,2,figsize=(6.3,2.9),layout='constrained')
    for cid,col in zip(IDS,COLORS):
        s=d[d.case_id==cid].sort_values('Cu0_um2cm')
        a.plot(s.Cu0_um2cm,s.Np30_m3,'-o',color=col,ms=3,label=cid)
        b.plot(s.Cu0_um2cm,s.ratio_vs_main,'-o',color=col,ms=3,label=cid)
    for ax in [a,b]:ax.set(xscale='log',xlabel='无支撑基准导流 / (μm²·cm)')
    a.set(ylabel='30 d累产 / m³',title='(a) 实际产量');a.legend(ncol=2,fontsize=6.5,frameon=False)
    b.set(ylabel='相对主方案累产比',title='(b) 导流参数敏感性');b.axhline(1,color='#aaa',lw=.6,ls='--')
    c.savefig(fig,'X3_residual_conductivity')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('stage',nargs='?',choices=['contrast','scenarios','cu','morphology','all'],default='all');a=ap.parse_args()
    if a.stage=='morphology':contrast_morphology()
    for name,fn in [('contrast',contrast),('scenarios',scenarios),('cu',cu)]:
        if a.stage in ['all',name]:fn()
