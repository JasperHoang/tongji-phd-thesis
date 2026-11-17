"""Data-backed supplementary engineering figures and the two-branch workflow."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent
os.environ['B106_PROJECT']=str(ROOT.parents[1])
os.environ['DSS_OUT']=str(ROOT/'outputs/main')
os.environ['DSS_SWEETSPOT_CSV']=str(ROOT/'working_scripts/dss_scripts/data/B106_layers_sweetspot.csv')
sys.path.insert(0,str(ROOT/'working_scripts/dss_scripts'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch,PathPatch
from matplotlib.lines import Line2D
import dss_common as c
import s1_eng_metrics as engineering
import make_figs as mf
c.ensure_out();c.setup_style()

def workflow():
    fig,ax=plt.subplots(figsize=(6.3,5.05));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,fc='#f5f7f9',ec='#566473'):
        ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=.7))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.1,linespacing=1.5)
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':.8,'color':'#566473'})
    ax.text(.25,.98,'工程甜点刻画',ha='center',va='top',fontsize=10,color='#a33d37')
    ax.text(.75,.98,'地质甜点刻画',ha='center',va='top',fontsize=10,color='#28764a')
    box(.025,.77,.45,.145,'二维闭合应力场 + 注入位置\n统一施工：134 组 PL3D 缝形','#fff5f3')
    box(.525,.77,.45,.145,'分层孔隙度、渗透率与含油性\n统一标准缝：几何、导流、生产制度','#f1f8f2')
    box(.025,.56,.45,.145,'冻结几何内的支撑剂运移\n有效支撑 / 部分单层 / 无支撑','#fff5f3')
    box(.525,.56,.45,.145,'标准缝逐深度产能扫描\n单位单面面积的 30 d 地面累产 g','#f1f8f2')
    box(.025,.36,.45,.13,'支撑后形态与逐层分区面积\n面积、形心、上下分配、连通性','#fff5f3')
    box(.525,.36,.45,.13,'地质供液剖面及分层平均值\n固定标准下的条件性供液能力','#f1f8f2')
    box(.16,.17,.68,.12,'逐层匹配：接触产能势与空间叠合\n近井接触单列，非负拟合 + 深度分块检验')
    box(.025,.015,.45,.10,'实际缝形的三维产能\n用于验证与条件排序')
    box(.525,.015,.45,.10,'双甜点图版与候选层段\n扩展情景和敏感性核查')
    for x in [.25,.75]:arrow((x,.77),(x,.71));arrow((x,.56),(x,.495));arrow((x,.36),(x,.295))
    arrow((.25,.115),(.30,.165));arrow((.70,.17),(.75,.12))
    c.savefig(fig,'F0_dual_workflow')

def mismatch():
    e=pd.read_csv(c.TAB/'eng_134.csv');df=c.layers();gs=e.inj_class.isin(c.GS_CLASSES)
    geom=pd.read_csv(ROOT.parent/'b106_chapter2_coupled_revision_20261102/evidence/all_134_verified.csv').set_index('case_id').reindex(e.case_id)
    fig=plt.figure(figsize=(6.3,5.4),layout='constrained')
    gr=fig.add_gridspec(2,2,width_ratios=[1,4],height_ratios=[3.3,1])
    a=fig.add_subplot(gr[0,0]);b=fig.add_subplot(gr[0,1],sharey=a);d=fig.add_subplot(gr[1,1],sharex=b)
    for ax in [a,b]:c.layer_background(ax,df,'ss_class',orient='h',alpha=.3,md_range=(1810,1980))
    a.plot(np.repeat(df.sigma_h_MPa,2),df[['top_MD_m','bot_MD_m']].values.ravel(),color='#29618b',lw=.8)
    a.set(xlim=(18,30),ylim=(1980,1810),xlabel='$\\sigma_{h,0}$ / MPa',ylabel='测深 MD / m',title='(a) 基础应力')
    b.vlines(e.inj_MD_m,c.to_MD(geom.top_u_m),c.to_MD(geom.bottom_u_m),color='#a9c8df',lw=1.4)
    b.scatter(e.inj_MD_m,e.body_MD_m,s=5,color='#252525',label='开度积分主体',zorder=3)
    b.scatter(e.inj_MD_m,e.cen_p_MD_m,s=4,color='#b33b32',label='有效支撑形心',zorder=3)
    b.plot([1818,1952],[1818,1952],'--',color='.5',lw=.7,label='注入位置')
    b.set(xlim=(1816,1954),title='(b) 裂缝范围、主体与支撑位置')
    b.tick_params(labelleft=False,labelbottom=False)
    b.legend(frameon=False,loc='lower left',fontsize=6.5)
    d.plot(e.inj_MD_m,100*e.R_GS,color='#537c9d',label='缝面接触')
    d.plot(e.inj_MD_m,100*e.R_GS_p,color='#ae4437',label='有效支撑接触')
    d.set(xlabel='注入测深 MD / m',ylabel='Ⅰ / Ⅱ 类面积占比 / %',ylim=(0,65),title='(c) 静态地质甜点接触')
    d.legend(frameon=False,ncol=2,fontsize=6.5)
    c.savefig(fig,'F1_exact_mismatch')
    s={'body_definition':'MD of max(sum_x w * dx), not maximum pixel aperture or propped centroid',
       'n':len(e),'n_inj_GS':int(gs.sum()),'n_body_GS':int(e.body_class.isin(c.GS_CLASSES).sum()),
       'n_body_GS_given_inj_GS':int((e.body_class.isin(c.GS_CLASSES)&gs).sum()),
       'mean_body_minus_inj_stress_MPa':float((e.body_sigma_MPa-e.inj_sigma_MPa)[gs].mean()),
       'median_support_GS_fraction_given_inj_GS':float(e.R_GS_p[gs].median()),
       'median_abs_support_centroid_offset_m':float(e.du_p_m.abs().median()),
       'mean_abs_offset_up_down_m':float(e.loc[e.propped_class.isin(['上偏','下偏']),'du_p_m'].abs().mean())}
    (ROOT/'evidence/exact_mismatch.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')

def sensitivity():
    df=c.layers();allrows=[];root=ROOT/'outputs/proppant_sensitivity'
    orig=c.load_proppant
    for k in [0,2]:
        c.load_proppant=lambda cid,k=k:orig(cid,scheme=k,root=root)
        for cid in c.CASES:
            r,_=engineering.metrics(cid,df);r['scheme_index']=k;allrows.append(r)
    c.load_proppant=orig
    main=pd.read_csv(c.TAB/'eng_134.csv');main['scheme_index']=1
    rows=pd.concat([pd.DataFrame(allrows),main],ignore_index=True)
    rows.to_csv(c.TAB/'engineering_three_schemes.csv',index=False,encoding='utf-8-sig')
    fig,axs=plt.subplots(2,1,figsize=(6.3,3.8),sharex=True,layout='constrained')
    for k,color,label in [(0,'#2976b5','0.15 mm，φ = 0.03'),(1,'#ae4437','0.15 mm，φ = 0.06'),(2,'#725f9c','0.30 mm，φ = 0.03')]:
        s=rows[rows.scheme_index==k].sort_values('inj_MD_m')
        axs[0].plot(s.inj_MD_m,s.A_p_m2,color=color,label=label,lw=.9)
        axs[1].plot(s.inj_MD_m,100*s.eta_p,color=color,lw=.9)
    axs[0].legend(ncol=3,fontsize=6.7,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.02))
    axs[0].set(ylabel='有效支撑面积 / m²')
    axs[1].set(ylabel='有效支撑面积比 / %',xlabel='注入测深 MD / m')
    c.savefig(fig,'E4_proppant_sensitivity')
    summ=pd.read_csv(root/'summary.csv')
    out={'n':len(summ),'max_mass_error':float(summ.mass_balance_rel_err.max()),
         'screenout_count':int(summ.t_screenout_s.notna().sum()),
         'schemes':rows.groupby('scheme_index')[['A_p_m2','eta_p']].agg(['min','median','max']).to_json(force_ascii=False)}
    (ROOT/'evidence/proppant_sensitivity_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')

def geometric_metrics():
    P=c.load_proppant('u020');df=c.layers();seg=P['front'];path=mf._geom.front_path(seg)
    reg=json.loads((ROOT.parents[1]/'research/b106_depth_sweep_134_20261011/sources_registry_134.json').read_text('utf-8'))
    snap=next(r for r in reg['cases'] if r['case_id']=='u020')['current_analysis']['source_snapshot']
    with np.load(snap) as z:
        nx,ny=int(z['nx']),int(z['ny']);order=np.argsort(z['depth_m'].reshape(ny,nx)[:,0])
        fill=z['fill_fraction'].reshape(ny,nx)[order]*z['active'].reshape(ny,nx)[order]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.3,3.3),layout='constrained',gridspec_kw={'width_ratios':[3.5,1]})
    for r in df.itertuples():
        if r.ss_class in c.GS_CLASSES:
            for ax in [a,b]:ax.axhspan(c.to_u(r.top_MD_m),c.to_u(r.bot_MD_m),color='#c6dfc8',alpha=.6,lw=0)
    clip=PathPatch(path,facecolor='none',edgecolor='none');a.add_patch(clip)
    im=a.pcolormesh(P['x'],P['u'],P['w']*1e3,cmap='Oranges',vmin=0,vmax=3,shading='nearest',rasterized=True)
    im.set_clip_path(clip);a.add_patch(PathPatch(path,facecolor='none',edgecolor='#263f62',lw=.9))
    a.plot(P['xs'],P['us'],'*',ms=8,mec='white',mfc='#263f62',mew=.5)
    xmin,xmax=seg[:,[0,2]].min(),seg[:,[0,2]].max();umin,umax=seg[:,[1,3]].min(),seg[:,[1,3]].max()
    a.annotate('',xy=(xmax,umax+4),xytext=(xmin,umax+4),arrowprops={'arrowstyle':'<->','lw':.7})
    a.text((xmin+xmax)/2,umax+3.8,'$L$',ha='center',va='bottom')
    a.annotate('',xy=(xmax+5,umax),xytext=(xmax+5,umin),arrowprops={'arrowstyle':'<->','lw':.7})
    a.text(xmax+6,(umin+umax)/2,'$H$',va='center')
    for lo,hi,label in [(umin,P['us'],'$H_{up}$'),(P['us'],umax,'$H_{down}$')]:
        a.annotate('',xy=(xmin-5,lo),xytext=(xmin-5,hi),arrowprops={'arrowstyle':'<->','lw':.7,'color':'#a7552f'})
        a.text(xmin-6,(lo+hi)/2,label,ha='right',va='center',fontsize=7)
    a.set(xlim=(-60,55),ylim=(48,-5),xlabel='$x$ / m',ylabel='相对深度 $u$ / m',title='(a) 前缘与注入位置')
    a.set_aspect('equal')
    lf=fill.sum(1)*(P['x'][1]-P['x'][0]);b.plot(lf,P['u'],lw=.8,color='#ad623a')
    b.fill_betweenx(P['u'],0,lf,color='#f0c39e',alpha=.5)
    for name,ks in [('U',(41,51)),('B',(52,62)),('D',(63,73))]:
        t=df[df.K.between(*ks)];lo=c.to_u(t.top_MD_m.min());hi=c.to_u(t.bot_MD_m.max())
        b.axhline(lo,color='.6',lw=.5,ls=':');b.text(78,(lo+hi)/2,name,ha='center',va='center')
    b.set(xlim=(0,88),ylim=(48,-5),xlabel='$\\ell_f(u)$ / m',title='(b) 横向覆盖长度')
    b.tick_params(labelleft=False)
    cb=fig.colorbar(im,ax=a,orientation='horizontal',fraction=.07,pad=.18,shrink=.7);cb.set_label('开度 / mm')
    c.savefig(fig,'F2_geometric_metrics')

if __name__=='__main__':
    workflow();mismatch();sensitivity();geometric_metrics()
