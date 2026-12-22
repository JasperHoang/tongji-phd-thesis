"""New Chinese figures from frozen result arrays. Never rewrites source data."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.colors import SymLogNorm,LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.gridspec import GridSpecFromSubplotSpec
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
RES=BASE/'fracture_stress_path_research_20261105';ZONE=BASE/'stress_zone_analysis_20260913';WELL=BASE/'well_line_stress_evolution_20260921';PROJ=BASE/'projected_recovery_20260915'
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Microsoft YaHei','Times New Roman'],'font.size':11,'axes.titlesize':12,'axes.labelsize':11,'axes.unicode_minus':False,'pdf.fonttype':42,'savefig.dpi':320,'axes.linewidth':.65,'mathtext.fontset':'stix','legend.fontsize':9})
ANGLES=[0,15,30,45,60,75];DS=[-5,0,5,10];COLORS=['#b64137','#76519d','#af7b34','#466b79'];manifest=[];series_audit=[]
end=pd.read_csv(RES/'terminal_metrics.csv');end=end[end.scope=='pay_all'].copy()
h=pd.read_csv(RES/'case_cluster_history.csv');h=h[h.scope=='pay_all']
def cid(d,a):return f'ds_{"m" if d<0 else "p"}{abs(d):02d}_a{a:03d}'
def time_series(v,name,expected=7):
    v=v.sort_values('day')
    assert len(v)==expected and v.day.is_unique, (name,len(v),v.day.tolist())
    assert np.all(np.diff(v.day.to_numpy())>0),name
    series_audit.append({'series':name,'days':v.day.tolist(),'unique_time':True})
    return v
def save(fig,n,caption,source,height=None):
    name=f'figure_06_{n:02d}';fig.savefig(OUT/(name+'.png'),bbox_inches='tight',facecolor='white');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
    manifest.append(dict(number=n,file=name+'.png',caption=caption,source=source,height_cm=height));print('FIGURE',n,flush=True)
def heat(ax,df,key,title,fmt='.2f',pct=False,cmap='viridis',lim=None):
    v=df.pivot(index='contrast_MPa',columns='angle_deg',values=key).loc[DS,ANGLES].to_numpy()*(100 if pct else 1)
    im=ax.imshow(v,cmap=cmap,aspect='auto',vmin=lim[0] if lim else None,vmax=lim[1] if lim else None)
    ax.set(xticks=range(6),xticklabels=[f'{a}°' for a in ANGLES],yticks=range(4),yticklabels=[f'{d:+g}' for d in DS],xlabel='井筒夹角',ylabel='层间水平应力差 / MPa',title=title)
    for i in range(4):
        for j in range(6):
            rgb=im.cmap(im.norm(v[i,j]))[:3];color='white' if np.dot(rgb,[.2126,.7152,.0722])<.46 else '#14232c'
            ax.text(j,i,format(v[i,j],fmt),ha='center',va='center',color=color,fontsize=10)
    return im

# 1: actual supplied geometry, dimensions and layer locations.
fig=plt.figure(figsize=(8.3,6.6));gs=fig.add_gridspec(2,3,height_ratios=[1.1,1],hspace=.35)
ax=fig.add_subplot(gs[0,:]);ax.set_xlim(0,300);ax.set_ylim(-60,0)
for lo,hi,col,label in [(-60,-40,'#c2c4b4','下伏岩层'),(-40,-20,'#e9c293','储层'),(-20,0,'#c2c4b4','上覆岩层')]:
    ax.axhspan(lo,hi,color=col);ax.text(15,(lo+hi)/2,label,va='center')
ax.plot([90,210],[-30,-30],'k--',lw=1.3,label='虚拟井轨迹（120 m）')
ax.set(xlabel='X / m',ylabel='Z / m',title='（a）三层模型剖面与储层位置');ax.legend(loc='upper right',frameon=False)
for j,a in enumerate([0,45,75]):
    ax=fig.add_subplot(gs[1,j],projection='3d');z=np.load(RES/'data'/f'{cid(0,a)}_native_faces.npz');v=z['vertices'].copy();v[:,:,:2]-=150
    coll=Poly3DCollection(v,facecolors=plt.get_cmap('tab10')((z['spatial_cluster']-1)%10),edgecolors='none',rasterized=True);ax.add_collection3d(coll)
    ax.set(xlim=(-65,65),ylim=(-75,75),zlim=(-60,0),xlabel='局部 x / m',ylabel='局部 y / m',zlabel='',title=f'（{chr(98+j)}）{a}°真实裂缝')
    ax.text2D(.88,.78,'Z / m',transform=ax.transAxes,fontsize=8,ha='center')
    ax.set_box_aspect((130,150,60));ax.view_init(26,-62);ax.tick_params(labelsize=8,pad=0);ax.xaxis.labelpad=0;ax.yaxis.labelpad=0;ax.zaxis.labelpad=1
save(fig,1,'分层计算域与重构裂缝几何','model audit; native_faces.npz',12)

# 2: exact cellwise section, no smoothing.
fig,axs=plt.subplots(2,3,figsize=(8.2,5.4),layout='constrained');norm=SymLogNorm(linthresh=.05,linscale=.8,vmin=-4,vmax=4)
for j,a in enumerate([0,30,75]):
    z=np.load(ZONE/'data'/f'{cid(0,a)}.npz');tri=z['triangle_xy_m'];day=np.flatnonzero(z['days']==365)[0]
    # Native unique triangle edges of the pressure-depleted region.
    selected=tri[z['delta_p_MPa'][day]<-.1];edges={}
    for t in selected:
        for s,e in [(0,1),(1,2),(2,0)]:
            pair=np.array([t[s],t[e]]);key=tuple(sorted(map(tuple,np.round(pair,7))))
            if key in edges:edges[key][0]+=1
            else:edges[key]=[1,pair]
    boundary=[r[1] for r in edges.values() if r[0]==1]
    for i,(key,label) in enumerate([('delta_Shmin_MPa',r'$\Delta S_{h,\min}$'),('delta_SHmax_MPa',r'$\Delta S_{H,\max}$')]):
        ax=axs[i,j];pc=PolyCollection(tri,array=z[key][day],cmap='RdBu_r',norm=norm,edgecolors='none',rasterized=True);ax.add_collection(pc)
        ax.add_collection(LineCollection(boundary,colors='#6b6b6b',linewidths=.35))
        ax.add_collection(LineCollection(z['fracture_segments_xy_m'],colors='black',linewidths=.45))
        w=z['virtual_well_xy_m'];ax.plot(w[:,0],w[:,1],'w--',lw=1)
        ax.set(xlim=(0,300),ylim=(0,300),aspect='equal',xticks=[0,150,300],yticks=[0,150,300],xlabel='X / m',ylabel='Y / m',title=f'{a}°：{label}')
cb=fig.colorbar(pc,ax=axs,shrink=.9,label='总水平主应力增量 / MPa',ticks=[-4,-1,-.2,-.05,0,.05,.2,1,4]);cb.set_ticklabels(['−4','−1','−0.2','−0.05','0','0.05','0.2','1','4'])
save(fig,2,'第365天储层中部总水平主应力增量与压降区边界（层间水平应力差0 MPa）','zone NPZ; z=-30 m',14)

g=pd.read_csv(ZONE/'growth_pressure_overlap.csv');g=g[g.day==365]
fig,axs=plt.subplots(1,2,figsize=(8.2,3.5),layout='constrained')
for ax,field,title in zip(axs,['Shmin_growth_low_dp_fraction','SHmax_growth_low_dp_fraction'],['最小水平主应力增长区','最大水平主应力增长区']):
    for d,c in zip(DS,COLORS):
        v=g[g.contrast_MPa==d].sort_values('angle_deg');ax.plot(v.angle_deg,100*v[field],'o-',color=c,ms=4,label=f'{d:+g} MPa')
    ax.set(title=title,xlabel='井筒夹角 / °',ylabel='增长区内弱压降面积占比 / %',xticks=ANGLES,ylim=(88,97));ax.grid(alpha=.2)
axs[1].legend(title='层间水平应力差',ncol=2,frameon=False)
save(fig,3,'应力增长区域内弱压降部分的面积占比','growth_pressure_overlap.csv',7)

rep=pd.read_csv(WELL/'representative_histories.csv');reg=pd.read_csv(WELL/'fixed_region_histories.csv')
fig,axs=plt.subplots(2,2,figsize=(8.2,6.3),layout='constrained')
for j,(a,s,name) in enumerate([(0,'SHmax','最大水平主应力'),(75,'Shmin','最小水平主应力')]):
    v=time_series(rep[(rep.contrast_MPa==0)&(rep.angle_deg==a)&(rep.stress==s)&(rep.role=='inner')],f'figure4_local_{a}_{s}')
    ax=axs[0,j];ax.plot(v.day,v.stress_MPa,'o-',c='#26788a',label='局部总应力');at=ax.twinx();at.plot(v.day,v.pressure_MPa,'s--',color='#b86245',ms=4,label='局部孔隙压力')
    ax.set(title=f'{a}°：{name}',xlabel='开采时间 / d',ylabel='总应力 / MPa');at.set_ylabel('孔隙压力 / MPa');ax.grid(alpha=.2)
    if j==0:ax.legend(loc='upper right',frameon=False);at.legend(loc='center right',frameon=False)
    v=time_series(reg[(reg.contrast_MPa==0)&(reg.angle_deg==a)&(reg.stress==s)&(reg.scope=='well_span')&(reg.orientation=='along_well')],f'figure4_along_well_{a}_{s}')
    ax=axs[1,j];ax.plot(v.day,v.mean_delta_MPa,'o-',color='#34485a');ax.set(xlabel='开采时间 / d',ylabel='井段平均应力增量 / MPa',title=f'{a}°：120 m井段长度加权均值');ax.grid(alpha=.2)
save(fig,4,'局部总应力恢复与井段平均卸载的空间尺度差异（层间水平应力差0 MPa）','representative_histories.csv; fixed_region_histories.csv',12)

# 5: depth-collapsed nodes and exact 10 m marginal bins, separately counted.
fig=plt.figure(figsize=(9.2,9.3));outer=fig.add_gridspec(2,3,left=.06,right=.98,bottom=.15,top=.96,wspace=.34,hspace=.32);norm=LogNorm(.01,2)
counts=[];projection_axes=[]
for j,a in enumerate(ANGLES):
    inn=GridSpecFromSubplotSpec(2,2,subplot_spec=outer[j//3,j%3],height_ratios=[1,4],width_ratios=[4,1.1],hspace=.04,wspace=.05)
    ax=fig.add_subplot(inn[1,0]);ta=fig.add_subplot(inn[0,0],sharex=ax);ra=fig.add_subplot(inn[1,1],sharey=ax);tm=ta.twinx();rm=ra.twiny()
    # Count scale above on right panel; mean scale below.
    ra.xaxis.set_label_position('top');ra.xaxis.tick_top();rm.xaxis.set_label_position('bottom');rm.xaxis.tick_bottom()
    d=np.load(PROJ/'node_data'/f'{cid(-5,a)}.npz');bins=[np.arange(-60,61,10),np.arange(-80,81,10)];bottoms=[np.zeros(12),np.zeros(16)]
    for typ,mark,barcol,linecol in [('matrix','o','#6086b5','#c7a10a'),('fracture','*','#e39a58','#b22f36')]:
        xyz=d[typ+'_xyz'];xy=xyz[:,:2]-150;hist=d[typ+'_history_MPa'][:,0];rec=d[typ+'_recovery_MPa'][0]
        keep=(abs(xy[:,0])<=60)&(abs(xy[:,1])<=80)&(xyz[:,2]>=-40)&(xyz[:,2]<=-20)
        elig=d[typ+'_eligible'][0].astype(bool)&keep;sel=elig&(rec>.01)&((hist[0]-hist.min(0))>.01)
        ax.scatter(*xy[elig&~sel].T,s=.6,c='#c5c5c5',marker='x',linewidths=.2,rasterized=True)
        ax.scatter(*xy[sel].T,c=rec[sel],s=2.4 if typ=='matrix' else 7,marker=mark,cmap='viridis',norm=norm,linewidths=0,rasterized=True)
        for k,edge in enumerate(bins):
            n,_=np.histogram(xy[sel,k],edge);sv,_=np.histogram(xy[sel,k],edge,weights=rec[sel]);mean=np.divide(sv,n,out=np.full(len(n),np.nan),where=n>0);center=(edge[1:]+edge[:-1])/2
            if k==0:ta.bar(center,n,width=10,bottom=bottoms[k],color=barcol,edgecolor='#777',linewidth=.2);tm.plot(center,mean,'o-' if typ=='matrix' else 's-',color=linecol,ms=2,lw=.8)
            else:ra.barh(center,n,height=10,left=bottoms[k],color=barcol,edgecolor='#777',linewidth=.2);rm.plot(mean,center,'o-' if typ=='matrix' else 's-',color=linecol,ms=2,lw=.8)
            bottoms[k]+=n;counts.append({'angle':a,'type':typ,'axis':k,'count':int(n.sum()),'mean':float(rec[sel].mean()) if sel.any() else None})
    ax.set(xlim=(-60,60),ylim=(-80,80),aspect='equal',anchor='NW',xlabel='局部 x / m',ylabel='局部 y / m',xticks=[-60,0,60],yticks=[-80,-40,0,40,80]);ax.text(.04,.93,f'{a}°',transform=ax.transAxes,fontweight='bold');ax.grid(alpha=.12)
    s=np.array([-60,60]);ang=np.deg2rad(a);ax.plot(s*np.cos(ang),-s*np.sin(ang),'k--',lw=.45)
    ta.set(ylim=(0,1500),yticks=[750,1500],ylabel='点数');tm.set(ylim=(0,.5),yticks=[0,.25,.5]);tm.set_ylabel('平均回升 / MPa',rotation=0);ra.set(xlim=(0,1500),xticks=[1500],xlabel='点数');rm.set(xlim=(0,.5),xticks=[.25,.5],xlabel='平均回升\n/ MPa')
    tm.yaxis.set_label_coords(1.04,1.14);tm.yaxis.label.set_horizontalalignment('right');tm.yaxis.label.set_verticalalignment('bottom');ra.xaxis.set_label_coords(.5,1.055)
    for x in [ax,ta,ra,tm,rm]:x.tick_params(labelsize=8,pad=1);x.xaxis.label.set_size(9);x.yaxis.label.set_size(9)
    ta.tick_params(labelbottom=False);ra.tick_params(labelleft=False)
    projection_axes.append((ax,ta,ra,tm,rm))
# Preserve equal physical XY scale and align the marginal bins to the actual axes box.
fig.canvas.draw()
for ax,ta,ra,tm,rm in projection_axes:
    b=ax.get_position();t=ta.get_position();r=ra.get_position()
    for other in (ta,tm):other.set_position([b.x0,t.y0,b.width,t.height])
    for other in (ra,rm):other.set_position([r.x0,b.y0,r.width,b.height])
fig.canvas.draw()
for ax,ta,ra,tm,rm in projection_axes:
    dx=ax.transData.transform((10,0))-ax.transData.transform((0,0));dy=ax.transData.transform((0,10))-ax.transData.transform((0,0))
    assert abs(np.linalg.norm(dx)-np.linalg.norm(dy))<1e-8
    assert abs(ax.transData.transform((0,0))[0]-ta.transData.transform((0,0))[0])<1e-8
    assert abs(ax.transData.transform((0,0))[1]-ra.transData.transform((0,0))[1])<1e-8
cax=fig.add_axes([.08,.065,.45,.014]);fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis'),cax=cax,orientation='horizontal',label='末值与已采样最小值之差 / MPa（对数色标）')
handles=[Line2D([],[],marker='o',ls='',c='#555',label='基质点'),Line2D([],[],marker='*',ls='',c='#555',label='裂缝点'),Line2D([],[],marker='x',ls='',c='#bcbcbc',label='未通过双阈值'),Patch(color='#6086b5',label='基质点数'),Patch(color='#e39a58',label='裂缝点数'),Line2D([],[],marker='o',c='#c7a10a',label='基质平均回升'),Line2D([],[],marker='s',c='#b22f36',label='裂缝平均回升')]
fig.legend(handles=handles,loc='lower right',bbox_to_anchor=(.98,.015),ncol=2,fontsize=9,frameon=False)
save(fig,5,'基质最小水平主应力与裂缝总法向应力的三维节点回升投影（层间水平应力差−5 MPa）','projected_recovery/node_data; actual seven states',18)
(OUT/'projection_count_audit.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding='utf-8')

fig,axs=plt.subplots(2,2,figsize=(8.2,6.2),layout='constrained')
for ax,key,title,cm,fmt in zip(axs.ravel(),['delta_total_MPa','pressure_drop_MPa','delta_effective_MPa','kappa_integral'],[r'（a）总法向增量 $\Delta S_n$ / MPa',r'（b）裂缝压降 $D_p$ / MPa',r'（c）有效法向增量 $\Delta S_n^\prime$ / MPa',r'（d）面积等效闭合路径系数 $\kappa_{eq}$'],['Blues_r','YlOrBr','YlOrRd','viridis'],['.2f','.3f','.2f','.3f']):
    im=heat(ax,end,key,title,fmt,cmap=cm);fig.colorbar(im,ax=ax,shrink=.82)
save(fig,6,'24组案例的全年裂缝面应力路径分解','terminal_metrics.csv',12)

fig,axs=plt.subplots(2,3,figsize=(8.5,6.5),sharex=True,sharey=True,layout='constrained')
for ax,a in zip(axs.ravel(),ANGLES):
    for d,c in zip(DS,COLORS):
        v=time_series(h[(h.angle_deg==a)&(h.contrast_MPa==d)&(h.day>0)],f'figure7_{d}_{a}',6)
        ax.plot(v.day,v.kappa_integral,'o-',c=c,ms=3,label=f'{d:+g} MPa');ax.fill_between(v.day,v.kappa_q05,v.kappa_q95,color=c,alpha=.11)
    ax.axhline(1,color='#888',ls='--',lw=.6);ax.set(title=f'{a}°',xlabel='开采时间 / d',ylabel=r'闭合路径系数 $\kappa$');ax.grid(alpha=.2)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,title='层间水平应力差')
save(fig,7,'累计裂缝闭合路径系数及其空间分布范围','case_cluster_history.csv',13)

st=pd.read_csv(RES/'interval_paths.csv');late=st[(st.scope=='pay_all')&(st.start_day==180)&(st.end_day==365)]
fig,axs=plt.subplots(1,2,figsize=(8.3,3.7),layout='constrained')
im=heat(axs[0],late,'pressure_drop_MPa','（a）后期平均压降 / MPa',fmt='.4f');fig.colorbar(im,ax=axs[0],shrink=.8)
im=heat(axs[1],late,'delta_total_MPa','（b）后期总法向应力增量 / MPa',fmt='.3f',cmap='RdBu_r',lim=(-.09,.09));fig.colorbar(im,ax=axs[1],shrink=.8)
save(fig,8,'第180—365天的裂缝压降与总法向应力变化','interval_paths.csv',7)

fig,axs=plt.subplots(2,2,figsize=(8.2,6.2),layout='constrained')
for ax,key,title in zip(axs.ravel(),['recovery_area_fraction','normal_recovery_mean_candidates_MPa','conductivity_retention','floor_area_fraction'],['（a）回升单元面积占比 / %','（b）回升单元内平均幅度 / MPa','（c）局部导流指标保持率 / %','（d）开度下限面积占比 / %']):
    pct=key!='normal_recovery_mean_candidates_MPa';im=heat(ax,end,key,title,fmt='.1f' if pct else '.3f',pct=pct);fig.colorbar(im,ax=ax,shrink=.82)
save(fig,9,'局部总法向应力回升、导流指标与开度下限的对比','terminal_metrics.csv',12)

ctrl=pd.read_csv(RES/'mechanical_controls/summary.csv');ids=ctrl.case_id.drop_duplicates().tolist()
fig,axs=plt.subplots(2,3,figsize=(8.5,6.2),sharex=True,sharey=True,layout='constrained')
for ax,key in zip(axs.ravel(),ids):
    g=ctrl[ctrl.case_id==key]
    for width,col in [(90,'#26788a'),(110,'#b66d3f')]:
        v=time_series(g[g.radius_m==width],f'figure10_{key}_{width}');ax.plot(v.day,v.C_gamma_mean_MPa,'o-',color=col,ms=3,label=f'控制域半宽{width} m');ax.fill_between(v.day,v.C_gamma_q05_MPa,v.C_gamma_q95_MPa,color=col,alpha=.14)
    ax.axhline(0,c='#777',lw=.6);ax.set(title=f'{g.contrast_MPa.iloc[0]:+g} MPa，{g.angle_deg.iloc[0]}°',xlabel='开采时间 / d',ylabel=r'外围载荷贡献 $C_\Gamma$ / MPa');ax.grid(alpha=.15)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
save(fig,10,'同孔压条件下外围载荷演化对裂缝法向应力的贡献','mechanical_controls/summary.csv',12)

fig,axs=plt.subplots(1,2,figsize=(8.2,3.7),layout='constrained')
for d,c in zip(DS,COLORS):
    g=end[end.contrast_MPa==d].sort_values('angle_deg');axs[0].plot(g.angle_deg,100*g.conductivity_retention,'o-',c=c,ms=3,label=f'{d:+g} MPa');axs[0].plot(g.angle_deg,100*g.pressure_only_C_retention,'x--',c=c,ms=3);axs[1].plot(g.angle_deg,100*g.mechanical_C_change_normalized_C0,'o-',c=c,ms=3)
axs[0].set(title='（a）实线：实际；虚线：总法向应力不变',ylabel='局部导流指标保持率 / %');axs[1].set(title='（b）实际与总法向应力不变之差',ylabel='保持率差值 / 百分点')
for ax in axs:ax.set(xlabel='井筒夹角 / °',xticks=ANGLES);ax.grid(alpha=.2)
axs[0].legend(frameon=False,fontsize=8,ncol=2)
save(fig,11,'实际裂缝水力响应与固定总法向应力的本构回代比较','terminal_metrics.csv',7)

z=np.load(RES/'data'/f'{cid(-5,45)}_native_faces.npz');mask=z['pay_mask'];area=z['area_m2'][mask];days=z['days'];avg=lambda a:np.average(a[:,mask],axis=1,weights=area)
fig,axs=plt.subplots(2,2,figsize=(8.2,6.1),layout='constrained')
for key,col,lab in [('Sn_MPa','#26788a','总法向应力'),('pf_MPa','#b86548','裂缝孔隙压力'),('Seff_MPa','#75619c','有效法向应力')]:axs[0,0].plot(days,avg(z[key]),'o-',c=col,ms=3,label=lab)
axs[0,0].set(ylabel='应力或压力 / MPa',title='（a）应力分解');axs[0,0].legend(frameon=False,fontsize=8)
axs[0,1].plot(days,avg(z['b_m'])*1000,'o-',c='#26788a');axs[0,1].axhline(.5,ls='--',c='#b86548',label='0.5 mm下限');axs[0,1].set(ylabel='面积平均开度 / mm',title='（b）开度');axs[0,1].legend(frameon=False)
C=avg(z['C_m3']);axs[1,0].plot(days,100*C/C[0],'o-',c='#26788a');axs[1,0].set(yscale='log',ylabel='导流指标保持率 / %（对数）',title='（c）全年导流指标')
floor=np.average(z['b_m'][:,mask]<=.0005+1e-10,axis=1,weights=area)*100;axs[1,1].plot(days,floor,'o-',c='#b86548');axs[1,1].set(ylabel='触及开度下限的面积 / %',title='（d）下限占比',ylim=(-5,105))
for ax in axs.ravel():ax.set_xscale('symlog',linthresh=2);ax.set_xlim(0,430);ax.set_xticks([0,2,30,365],labels=['0','2','30','365']);ax.set_xlabel('开采时间 / d（2 d后对数间距）');ax.grid(alpha=.2)
save(fig,12,'−5 MPa、45°案例的早期闭合与后期回升时序','native_faces.npz; angle45_closure_audit',12)
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'time_series_audit.json').write_text(json.dumps(series_audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('COMPLETE',len(manifest),flush=True)
