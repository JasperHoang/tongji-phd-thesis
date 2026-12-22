from pathlib import Path
import json,itertools
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
R=Path(__file__).resolve().parent;B=R.parent;RES=B/'fracture_stress_path_research_20261105';ZONE=B/'stress_zone_analysis_20260913';O=R/'figures'
plt.rcParams.update({'font.family':['Microsoft YaHei','Times New Roman'],'font.size':11,'axes.titlesize':12,'axes.labelsize':11,'axes.unicode_minus':False,'pdf.fonttype':42,'savefig.dpi':320,'axes.linewidth':.65,'mathtext.fontset':'stix'})
DS=[-5,0,5,10];ANGLES=[0,15,30,45,60,75];manifest=json.loads((O/'figure_manifest.json').read_text(encoding='utf-8'))
manifest=[f for f in manifest if f['number']<=12];audit=[]
def cid(d,a):return f'ds_{"m" if d<0 else "p"}{abs(d):02d}_a{a:03d}'
def save(fig,n,caption,source,note):
    name=f'figure_06_{n:02d}';fig.savefig(O/(name+'.png'),bbox_inches='tight',facecolor='white');fig.savefig(O/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
    manifest.append(dict(number=n,file=name+'.png',caption=caption,source=source,note=note));print('FIGURE',n,flush=True)
def boundaries(v):
    edges={}
    for tri in v:
        for s,e in [(0,1),(1,2),(2,0)]:
            pair=np.array([tri[s],tri[e]]);key=tuple(sorted(map(tuple,np.round(pair,7))))
            if key in edges:edges[key][0]+=1
            else:edges[key]=[1,pair]
    return [v[1] for v in edges.values() if v[0]==1]
norm=SymLogNorm(linthresh=.05,linscale=.8,vmin=-4,vmax=4);ticks=[-4,-1,-.2,-.05,0,.05,.2,1,4];tl=['−4','−1','−0.2','−0.05','0','0.05','0.2','1','4']
for di,d in enumerate(DS):
    loaded=[np.load(ZONE/'data'/f'{cid(d,a)}.npz') for a in ANGLES]
    for si,(key,title,symbol) in enumerate([('delta_Shmin_MPa','最小水平主应力',r'$\Delta S_{h,\min}$'),('delta_SHmax_MPa','最大水平主应力',r'$\Delta S_{H,\max}$')]):
        fig,axs=plt.subplots(2,3,figsize=(8.6,7.1));fig.subplots_adjust(left=.075,right=.91,bottom=.105,top=.92,wspace=.24,hspace=.34)
        for j,(a,z,ax) in enumerate(zip(ANGLES,loaded,axs.ravel())):
            i=np.flatnonzero(z['days']==365)[0];tri=z['triangle_xy_m'];v=z[key][i];ax.add_collection(PolyCollection(tri,array=v,cmap='RdBu_r',norm=norm,edgecolors='none',rasterized=True))
            bd=boundaries(tri[z['delta_p_MPa'][i]<-.1]);ax.add_collection(LineCollection(bd,colors='#666666',linewidths=.5))
            fs=z['fracture_segments_xy_m'];ax.add_collection(LineCollection(fs,colors='white',linewidths=2.2));ax.add_collection(LineCollection(fs,colors='#171717',linewidths=.9))
            w=z['virtual_well_xy_m'];ax.plot(w[:,0],w[:,1],color='white',lw=2);ax.plot(w[:,0],w[:,1],'--',c='#a2248c',lw=1.05)
            ax.set(xlim=(0,300),ylim=(0,300),aspect='equal',xticks=[0,100,200,300],yticks=[0,100,200,300],xlabel='水平坐标 X / m',ylabel='水平坐标 Y / m',title=f'（{chr(97+j)}）井筒夹角 {a}°');ax.tick_params(labelsize=9)
            audit.append({'figure':13+di*2+si,'case':cid(d,a),'field':key,'min':float(v.min()),'max':float(v.max()),'outside_color_count':int((abs(v)>4).sum()),'total_elements':len(v),'data_modified':False})
        cax=fig.add_axes([.936,.19,.018,.61]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='RdBu_r'),cax=cax,extend='both',ticks=ticks);cb.set_ticklabels(tl);cb.set_label(symbol+' / MPa')
        fig.suptitle(f'层间水平应力差 {d:+g} MPa · 第365天 · z = −30 m',fontsize=12)
        fig.legend(handles=[Line2D([],[],c='#171717',lw=1.2,label='真实裂缝剖面迹线'),Line2D([],[],c='#a2248c',ls='--',label='虚拟水平井'),Line2D([],[],c='#666',lw=.7,label='压降0.10 MPa边界')],loc='lower center',ncol=3,frameon=False,fontsize=9)
        save(fig,13+di*2+si,f'{d:+g} MPa层间水平应力差下的{title}增量分布','24-case native XY section arrays','相对于各点平衡第0天；完整300 m×300 m水平剖面。黑色裂缝迹线采用白色描边增强辨识度，未改变应力数值或裂缝位置。所有工况共用对称对数色标，绝对值不大于0.05 MPa时采用线性映射；色标两端箭头表示超界值。')
    fig=plt.figure(figsize=(8.8,7.4));fig.subplots_adjust(left=.02,right=.89,bottom=.04,top=.94,wspace=.01,hspace=.08)
    for j,a in enumerate(ANGLES):
        ax=fig.add_subplot(2,3,j+1,projection='3d');z=np.load(RES/'data'/f'{cid(d,a)}_native_faces.npz');v=z['vertices'].copy();v[:,:,:2]-=150;ds=z['Sn_MPa'][-1]-z['Sn_MPa'][0]
        fc=plt.cm.RdBu_r(norm(ds));ax.add_collection3d(Poly3DCollection(v,facecolors=fc,edgecolors='none',rasterized=True,zsort='average'))
        edges=boundaries(v);ax.add_collection3d(Line3DCollection(edges,colors='#20242a',linewidths=.5))
        # Wire frames only: interfaces do not hide the actual fracture surfaces.
        for zz in [-60,-40,-20,0]:
            ax.plot([-65,65,65,-65,-65],[-70,-70,70,70,-70],[zz]*5,c='#8f9aa2',lw=.45,ls='-' if zz in [-40,-20] else ':')
        for xx,yy in itertools.product([-65,65],[-70,70]):ax.plot([xx,xx],[yy,yy],[-60,0],c='#b7bfc4',lw=.4)
        t=np.array([-60,60]);theta=np.deg2rad(a);ax.plot(t*np.cos(theta),-t*np.sin(theta),[-30,-30],'--',c='#a2248c',lw=1.1)
        ax.set(xlim=(-65,65),ylim=(-70,70),zlim=(-60,0),xticks=[-60,0,60],yticks=[-60,0,60],zticks=[-60,-40,-20,0],xlabel='x / m',ylabel='y / m',title=f'（{chr(97+j)}）{a}°')
        ax.text2D(.02,.78,'z / m',transform=ax.transAxes,fontsize=9)
        ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
        ax.set_box_aspect((130,140,60));ax.view_init(elev=25,azim=45);ax.tick_params(labelsize=8,pad=0);ax.xaxis.labelpad=ax.yaxis.labelpad=0
        ax.xaxis.pane.fill=ax.yaxis.pane.fill=ax.zaxis.pane.fill=False;ax.grid(False)
        area=z['area_m2'];audit.append({'figure':21+di,'case':cid(d,a),'field':'Sn365_minus_Sn0','min':float(ds.min()),'max':float(ds.max()),'outside_color_area_fraction':float(area[abs(ds)>4].sum()/area.sum()),'data_modified':False})
    cax=fig.add_axes([.925,.17,.018,.65]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='RdBu_r'),cax=cax,ticks=ticks,extend='both');cb.set_ticklabels(tl);cb.set_label('裂缝总法向应力增量 / MPa')
    fig.suptitle(f'层间水平应力差 {d:+g} MPa · 完整裂缝面 · 第365天',fontsize=12)
    save(fig,21+di,f'{d:+g} MPa工况的三维裂缝形态及总法向应力增量','native_faces.npz; every supplied triangle','模型中心130 m×140 m×60 m局部视域，保留完整裂缝面，计算域未缩小。各子图采用统一观察方位，坐标及裂缝几何未旋转。灰框z=−20 m和−40 m对应储层顶、底界面；紫虚线为虚拟井。颜色为实际界面总法向应力增量，黑线为裂缝边界；共用±4 MPa色标，超界值使用端部颜色。')
(O/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'expanded_figure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('NATIVE_INCREMENT_RANGE',min(x['min'] for x in audit if x['field']=='Sn365_minus_Sn0'),max(x['max'] for x in audit if x['field']=='Sn365_minus_Sn0'),flush=True)
# Generate the three other projection groups using the identical audited sampling/bin code.
s=(R/'make_chinese_figures.py').read_text(encoding='utf-8');start=s.index('fig=plt.figure(',s.index('save(fig,4,'));stop=s.index("fig,axs=plt.subplots(2,2",start)
block=s[start:stop]
prefix=s[:s.index('# 1:')]
for di,d in enumerate([0,5,10]):
    src=prefix+block.replace('cid(-5,a)',f'cid({d},a)').replace('save(fig,5,',f'save(fig,{25+di},').replace('层间水平应力差−5 MPa',f'层间水平应力差{d:+g} MPa').replace("'projection_count_audit.json'",f"'projection_count_audit_{d}.json'")
    scope={'__file__':str(R/'make_chinese_figures.py')};exec(compile(src,'projection_group','exec'),scope);manifest.extend(scope['manifest'])
(O/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
