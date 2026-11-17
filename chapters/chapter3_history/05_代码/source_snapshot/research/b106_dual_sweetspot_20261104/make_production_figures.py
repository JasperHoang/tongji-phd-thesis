"""Publication figures from verified production arrays; no edits to source data."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
BASE=HERE.parent/'b106_productivity_20261027'; DATA=HERE/'outputs/batch134_G1'
OLD=HERE.parent/'b106_chapter2_coupled_revision_20261102'
OUT=HERE/'outputs/main/figs'; OUT.mkdir(exist_ok=True)
EVID=HERE/'evidence'; EVID.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE))
from case_input import load_case, MD_SCALE, MD_ORIGIN_M
from plot_batch_overview import load_table, STRATA_CSV, STRATA_FILL, tex

plt.rcParams.update({'font.family':['Microsoft YaHei','Arial','DejaVu Sans'],
 'font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'axes.unicode_minus':False,
 'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
 'legend.frameon':False,'legend.fontsize':8,'lines.linewidth':1.15,
 'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
IDS=['u020','u041','u043','u052','u062','u127']
LABELS=['下T形','上T形','工字形','基础扩展（长条）','工字形','基础扩展（近圆）']
COLORS=['#2677b5','#e18432','#ab4152','#347a5b','#8461a0','#666666']
CLASS={'砂质层':'#d9a441','泥质层':'#6b6b6b','C73底部':'#4a6fa5'}
CLASS_LABEL=['砂质代理类','泥质代理类','C73底部赋值类']
ZONE={'有效支撑':'#b2182b','部分单层':'#f4a582','无支撑':'#d1d1d1'}
BOUNDS=[0,.01,.03,.1,.3,.6,1,2,3]
CMAP=ListedColormap(['#fafafa','#fff2be','#fee391','#fec44f','#fe9929','#ec7014','#cc4c02','#8c1d04'])
NORM=BoundaryNorm(BOUNDS,CMAP.N)
source_hashes={}; stats=[]
def record(p):
    source_hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=450,bbox_inches='tight',pad_inches=.04)
    fig.savefig(OUT/f'{name}_preview.png',dpi=130,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def colourbar(fig,axes,orientation='horizontal'):
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=NORM,cmap=CMAP),ax=axes,
        orientation=orientation,shrink=.90,pad=.045,aspect=48 if orientation=='horizontal' else 40,
        spacing='uniform',ticks=BOUNDS)
    cb.ax.minorticks_off();cb.set_label('基质压降 / MPa')
    cb.set_ticklabels(['0','0.01','0.03','0.1','0.3','0.6','1','2','3'])
    return cb

def spatial(cid):
    d=DATA/f'{cid}_s1_actual'
    for p in [d/'fields.npz',d/'summary.json']:record(p)
    with np.load(d/'fields.npz',allow_pickle=False) as f: fields={k:f[k] for k in f.files}
    meta=json.loads((d/'summary.json').read_text('utf-8'))
    c=load_case(cid,1,HERE.parent/'b106_proppant_transport_20261026/outputs/batch134')
    g=meta['model']['grid']; c0=g['core_cols_pl3d'][0];i0=c0+g['ix0']; dx=fields['dx']
    xe=c.x[c0]-.5*dx[i0]-dx[:i0].sum()+np.r_[0,np.cumsum(dx)]-c.source_x
    ze=(np.r_[fields['md_top'][0],fields['md_bot']]-MD_ORIGIN_M)/MD_SCALE-c.source_u
    p=ROOT/f'research/b106_integrated_report_20261010/delivery/Chang7_B106_124_Rainbow_Integrated_20261010/cases/{cid}/raw/state_00090.000s.npz'
    record(p)
    with np.load(p,allow_pickle=False) as f: seg=f['front_segments_m'].copy()
    seg[:,[0,2]]-=c.source_x;seg[:,[1,3]]-=c.source_u
    assert fields['D_matrix_y0_Pa'].shape==(len(ze)-1,len(xe)-1)
    return fields,meta,xe,ze,seg.reshape(-1,2,2)

def front(ax,seg):
    lc=LineCollection(seg,colors='#202020',linewidths=.65,zorder=5)
    lc.set_path_effects([pe.Stroke(linewidth=1.35,foreground='white'),pe.Normal()])
    ax.add_collection(lc)
def panel(ax,xe,ye,D,title,plane='XZ',seg=None):
    assert D.shape==(len(ye)-1,len(xe)-1)
    assert D.min() >= -1e-6 and D.max() <= 3.000003
    ax.pcolormesh(xe,ye,D,cmap=CMAP,norm=NORM,shading='flat',rasterized=True)
    xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2
    if D.min()<.1<D.max():
        ax.contour(xc,yc,D,levels=[.1],colors=['#277da8'],linestyles='--',linewidths=.65,zorder=4)
    if plane=='XZ':
        ax.set(xlim=(-70,70),ylim=(50,-50),xlabel='x / m',ylabel='z / m')
        ax.set_xticks([-60,0,60]);ax.set_yticks([-40,0,40])
        if seg is not None:front(ax,seg)
    elif plane=='XY':
        ax.set(xlim=(-70,70),ylim=(0,100),xlabel='x / m',ylabel='y / m')
        ax.set_xticks([-60,0,60]);ax.set_yticks([0,50,100])
    else:
        ax.set(xlim=(0,100),ylim=(50,-50),xlabel='y / m',ylabel='z / m')
        ax.set_xticks([0,50,100]);ax.set_yticks([-40,0,40])
    ax.plot(0,0,'*',ms=6.5,mec='white',mfc='#202020',mew=.6,zorder=6,clip_on=False)
    ax.set_title(title,loc='left',pad=4)
    # Equal physical scaling within each plane; the panels show a local window.
    ax.set_aspect('equal',anchor='N');ax.tick_params(labelsize=8)

def overview():
    record(DATA/'runs_summary.csv'); record(STRATA_CSV)
    tab,meta,counts=load_table(DATA,30); assert counts=={'actual':134,'infinite':134}
    tab.to_csv(EVID/'production_overview_134.csv',index=False,encoding='utf-8-sig')
    strata=pd.read_csv(STRATA_CSV); lt=pd.read_csv(BASE/'data/layer_table_K1_135.csv')
    fig,axs=plt.subplots(5,1,figsize=(12.3,7.4),sharex=True,
        gridspec_kw={'height_ratios':[.14,1.25,.72,.83,.86]})
    x=tab.perf_MD_m.values; xmin=x[0]-2.5;xmax=x[-1]+2.5
    for ax in axs[1:]:
        for r in strata.itertuples():
            ax.axvspan(r.top_MD_m,r.bottom_MD_m,color=STRATA_FILL.get(r.name,'#eee'),lw=0,zorder=0)
            ax.axvline(r.top_MD_m,color='#999',ls='--',lw=.45,zorder=.5)
    # Named pandas row attributes cannot safely represent the column `class`.
    for _,r in lt.iterrows():axs[0].axvspan(r.top_MD_m,r.bot_MD_m,color=CLASS[r['class']],lw=0)
    axs[0].set_yticks([]);axs[0].set_ylabel('(a) K层\n分类',rotation=0,ha='right',va='center',fontsize=9)
    for r in strata.itertuples():
        lo,hi=max(r.top_MD_m,xmin),min(r.bottom_MD_m,xmax)
        if hi-lo>6:axs[0].text((lo+hi)/2,1.4,tex(r.name),transform=axs[0].get_xaxis_transform(),ha='center',fontsize=10)
    a=axs[1]
    a.plot(x,tab.Np_infinite_m3,'-o',color='#b2182b',mfc='white',ms=3,mew=.7,lw=.7,label='近似无限导流')
    a.plot(x,tab.Np_actual_m3,color='#555',lw=.65)
    for cls,label in zip(CLASS,CLASS_LABEL):
        m=tab.perf_class==cls
        a.scatter(x[m],tab.loc[m,'Np_actual_m3'],s=12,color=CLASS[cls],edgecolor='#333',lw=.4,label=f'有限导流 · {label}',zorder=4)
    a.set(yscale='log',ylim=(tab.Np_actual_m3.min()*.65,tab.Np_infinite_m3.max()*2),ylabel='30 d累产 / m³')
    a.set_title('(b) 地面累计产油量',loc='left');a.legend(ncol=4,loc='lower right',bbox_to_anchor=(1,1.01),fontsize=8)
    for cid in IDS:
        r=tab[tab.case_id==cid].iloc[0]
        a.text(r.perf_MD_m,tab.Np_infinite_m3.max()*1.7,cid,ha='center',va='top',rotation=90,fontsize=7.5,color='#555')
    a=axs[2];a.plot(x,tab.etaC,'-o',ms=2.3,color='#215e87',lw=.7)
    a.set(ylim=(0,min(1.05,tab.etaC.max()*1.2)),ylabel='导流效率 η$_C$');a.set_title('(c) 有限导流与参照累产比',loc='left')
    a=axs[3];bottom=np.zeros(len(tab))
    for key,cls in zip(['sand','mud','C73'],CLASS):
        v=tab['share_'+key].values;a.bar(x,v,bottom=bottom,width=.84*MD_SCALE,color=CLASS[cls],lw=0);bottom+=v
    assert np.allclose(bottom,1)
    beyond=tab.share_beyond_table.values;m=beyond>.001
    a.bar(x[m],beyond[m],bottom=1-beyond[m],width=.84*MD_SCALE,fill=False,hatch='////',edgecolor='#333',lw=0)
    a.set(ylim=(0,1.03),yticks=[0,.5,1],ylabel='入流份额');a.set_title('(d) 累计缝面入流分配',loc='left')
    a.legend(handles=[Patch(fc=CLASS[c],label=l) for c,l in zip(CLASS,CLASS_LABEL)]+[Patch(fc='none',ec='#444',hatch='////',label='其中层表外延拓')],ncol=4,loc='lower right',bbox_to_anchor=(1,1.01),fontsize=8)
    a=axs[4];bottom=np.zeros(len(tab))
    for z,col in ZONE.items():
        v=tab[z+'_m2'].values;a.bar(x,v,bottom=bottom,width=.84*MD_SCALE,color=col,lw=0,label=z);bottom+=v
    a.set(ylabel='单面面积 / m²',ylim=(0,2200),xlabel='注入 MD / m');a.set_title('(e) 导流赋值分区',loc='left')
    a.legend(ncol=3,loc='lower right',bbox_to_anchor=(1,1.01),fontsize=8)
    axs[0].set_xlim(xmin,xmax)
    fig.subplots_adjust(left=.065,right=.995,top=.945,bottom=.075,hspace=.48)
    save(fig,'P1_production_overview')
    return tab

def representatives(tab):
    fig=plt.figure(figsize=(6.3,6.6),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1.0,1.0])
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
    for i,cid in enumerate(IDS):
        for mode,ls in [('actual','-'),('infinite','--')]:
            p=DATA/f'{cid}_s1_{mode}/timeseries.csv';record(p);t=pd.read_csv(p)
            a.loglog(t.t_day,t.q_sc_m3d,color=COLORS[i],ls=ls,lw=1.05,label=cid if mode=='actual' else None)
    a.set(xlabel='生产时间 / d',ylabel='地面产油速率 / (m³·d$^{-1}$)')
    a.set_title('(a) 产油速率随时间变化',loc='left');a.grid(which='major',lw=.4,alpha=.25)
    a.legend(ncol=3,loc='upper right',fontsize=8)
    styleleg=a.legend(handles=[Line2D([],[],color='#333',label='有限导流'),Line2D([],[],color='#333',ls='--',label='近似无限导流')],ncol=2,loc='lower left',fontsize=7.8)
    a.add_artist(styleleg)
    # Restore case legend after the style legend.
    a.legend(handles=[Line2D([],[],color=co,label=cid) for co,cid in zip(COLORS,IDS)],ncol=3,loc='upper right',fontsize=8)
    for n,cid in enumerate(IDS):
        r=tab[tab.case_id==cid].iloc[0];bottom=0
        for key,cls in zip(['sand','mud','C73'],CLASS):
            v=r['share_'+key]*r.Np_actual_m3;b.bar(n,v,bottom=bottom,color=CLASS[cls],width=.67);bottom+=v
        b.text(n,bottom+.4,f'{r.etaC:.2f}',ha='center',fontsize=8)
        bottom=0
        for z,col in ZONE.items():
            v=r[z+'_m2'];c.bar(n,v,bottom=bottom,color=col,width=.67);bottom+=v
    for ax in [b,c]:ax.set_xticks(range(6),IDS,rotation=45,ha='right',fontsize=8)
    b.set(ylabel='30 d累产 / m³',ylim=(0,tab[tab.case_id.isin(IDS)].Np_actual_m3.max()*1.32));b.set_title('(b) 累产按入流份额分配',loc='left',fontsize=9)
    b.legend(handles=[Patch(fc=CLASS[k],label=l) for k,l in zip(CLASS,['砂质','泥质','C73底部'])],ncol=2,loc='upper left',fontsize=7.6)
    c.set(ylabel='单面面积 / m²',ylim=(0,2300));c.set_title('(c) 导流赋值分区',loc='left',fontsize=9)
    c.legend(handles=[Patch(fc=v,label=k) for k,v in ZONE.items()],loc='upper left',ncol=2,fontsize=7.4)
    save(fig,'P2_representative_production')

def final_cases():
    fig,axs=plt.subplots(3,2,figsize=(6.3,7.1),layout='constrained')
    for i,(ax,cid,label) in enumerate(zip(axs.ravel(),IDS,LABELS)):
        f,meta,xe,ze,seg=spatial(cid);D=f['D_matrix_y0_Pa']/1e6
        tag=cid+('*' if cid=='u062' else '†' if cid=='u127' else '')
        panel(ax,xe,ze,D,f'({chr(97+i)}) {tag}  {label}',seg=seg)
        xx=(xe[:-1]+xe[1:])/2;zz=(ze[:-1]+ze[1:])/2
        inside=(abs(zz[:,None])<=50)&(abs(xx[None,:])<=70)
        area=np.diff(ze)[:,None]*np.diff(xe)[None,:]
        stats.append({'case_id':cid,'max_drawdown_MPa':float(D.max()),
            'local_XZ_cell_center_window_area_ge_0p1MPa_m2':float(area[inside&(D>=.1)].sum()),
            'local_window_x_m':[-70,70],'local_window_z_m':[-50,50],
            'values_sha256':hashlib.sha256(f['D_matrix_y0_Pa'].tobytes()).hexdigest()})
    colourbar(fig,axs);save(fig,'P5_matrix_final_cases')

def evolution_and_orthogonal():
    p=DATA/'u020_s1_actual/matrix_time_fields.npz'
    if not p.exists():return False
    record(p)
    f=np.load(p);D=f['D_matrix_Pa']/1e6
    fields,meta,xe,ze,seg=spatial('u020');ye=np.r_[0,np.cumsum(fields['dy'])]
    ix=int(np.argmin(abs((xe[:-1]+xe[1:])/2)));iz=int(np.argmin(abs((ze[:-1]+ze[1:])/2)))
    _,_,_,_,seg=spatial('u020')
    fig,axs=plt.subplots(3,3,figsize=(6.3,6.3),layout='constrained',gridspec_kw={'width_ratios':[1.4,1.4,1]})
    for row,day in enumerate([1.,7.,30.]):
        n=list(f['snap_days']).index(day);v=D[n]
        for col,(x,y,data,plane) in enumerate([(xe,ye,v[iz,:,:],'XY'),(xe,ze,v[:,0,:],'XZ'),(ye,ze,v[:,:,ix],'YZ')]):
            panel(axs[row,col],x,y,data,f'({chr(97+row*3+col)}) {day:g} d · {plane}',plane,seg if plane=='XZ' else None)
    colourbar(fig,axs);save(fig,'P4_matrix_evolution')
    # Five near-fracture times are also supplied as a standalone full sequence.
    fig,axs=plt.subplots(5,1,figsize=(4.3,12.3),layout='constrained')
    for n,(ax,day) in enumerate(zip(axs,f['snap_days'])):
        panel(ax,xe,ze,D[n,:,0,:],f'({chr(97+n)}) {day:g} d',seg=seg)
    colourbar(fig,axs);save(fig,'supplement_matrix_evolution_five_times')
    fig,axs=plt.subplots(1,3,figsize=(6.3,2.7),layout='constrained',gridspec_kw={'width_ratios':[1.4,1.4,1]});v=D[-1]
    for ax,(x,y,data,plane),letter in zip(axs,[(xe,ye,v[iz,:,:],'XY'),(xe,ze,v[:,0,:],'XZ'),(ye,ze,v[:,:,ix],'YZ')],'abc'):
        panel(ax,x,y,data,f'({letter}) {plane}',plane,seg if plane=='XZ' else None)
    colourbar(fig,axs);save(fig,'P6_matrix_orthogonal')
    return True

rep_only='--representatives-only' in sys.argv
if rep_only:
    assert all((HERE/'outputs/jobs'/f'G1_{cid}_{mode}'/'row.json').is_file() for cid in IDS for mode in ['actual','infinite'])
    tab,_,_=load_table(DATA,30);tab=tab[tab.case_id.isin(IDS)].copy()
    assert len(tab)==6 and np.isfinite(tab[['Np_actual_m3','Np_infinite_m3']]).all().all()
    tab.to_csv(EVID/'representative_production_table_used.csv',index=False,encoding='utf-8-sig')
    record(EVID/'representative_production_table_used.csv')
    representatives(tab);final_cases()
elif '--time-only' not in sys.argv:
    tab=overview();representatives(tab);final_cases()
complete=all((OUT/f'{name}.png').is_file() for name in ['P4_matrix_evolution','P6_matrix_orthogonal']) if rep_only else evolution_and_orthogonal()
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in source_hashes.items())
if stats:(EVID/'matrix_final_cases_display.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
(EVID/('representative_figure_audit.json' if rep_only else 'time_figure_audit.json' if '--time-only' in sys.argv else 'new_figure_audit.json')).write_text(json.dumps({
 'source_hashes':source_hashes,'sources_preserved':True,'matrix_colour_bounds_MPa':BOUNDS,
 'matrix_colour_spacing':'equal visual spacing for unequal physical intervals',
 'raw_values_unchanged':True,'time_figures_ready':complete,'pressure_contour_MPa':.1,
 'all_cases_same_colour_scale':True,'all_times_same_colour_scale':True,
 'spatial_render':'native cell values; no smoothing; physical equal aspect; local window'},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'time_figures_ready':complete,'output':str(OUT)},ensure_ascii=False))
