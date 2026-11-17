"""Redraw affected figures from numerical arrays; original result files stay unchanged."""
from pathlib import Path
import sys,inspect,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
REV=Path(__file__).resolve().parent;BASE=REV.parent
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
import make_figs as m
c.setup_style(8);c.FIG=REV/'figures'
src=inspect.getsource(m.fig_E2).replace('产能网格面积','生产控制体面积').replace('\\\\eta_p','f_p').replace('支撑效率','有效支撑面积比')
exec(compile(src,'<revised E2>','exec'),m.__dict__)
m.fig_E2()
m.fig_E3()

# Same six physical fractures and common scale as the original geometry gallery.
cases=[('u020','下T型'),('u041','上T型'),('u043','工字型'),('u052','基础扩展（长条）'),('u062','工字型'),('u127','基础扩展（近圆）')]
fig,axs=plt.subplots(3,2,figsize=(6.3,6.0),sharex=True,sharey=True,layout='compressed')
audit=[]
for i,(ax,(cid,label)) in enumerate(zip(axs.flat,cases)):
    p=c.load_proppant(cid)
    im=ax.pcolormesh(p['x'],p['u']-p['us'],np.ma.masked_where(~p['frac'],p['w']*1e3),shading='nearest',cmap='jet',vmin=0,vmax=3,rasterized=True)
    seg=p['front'].copy();seg[:,[1,3]]-=p['us'];path=m._geom.front_path(seg)
    clip=PathPatch(path,facecolor='none',edgecolor='none');ax.add_patch(clip);im.set_clip_path(clip)
    ax.add_patch(PathPatch(path,facecolor='none',edgecolor='#30343a',lw=.6))
    ax.plot(p['xs'],0,'o',ms=3,mfc='white',mec='k',mew=.6)
    tag=cid+('*' if cid=='u062' else '†' if cid=='u127' else '')
    ax.set(xlim=(-60,60),ylim=(35,-35),aspect='equal',xticks=[-50,0,50],yticks=[-20,0,20])
    ax.set_title(f'({chr(97+i)}) {label}  {tag}',fontsize=7.5)
    audit.append({'case_id':cid,'width_array_sha256':hashlib.sha256(p['w'].tobytes()).hexdigest(),'front_sha256':hashlib.sha256(p['front'].tobytes()).hexdigest()})
for ax in axs[:,0]:ax.set_ylabel('相对注入深度 z / m')
for ax in axs[-1]:ax.set_xlabel('水平位置 x / m')
cb=fig.colorbar(im,ax=axs,orientation='horizontal',pad=.025,shrink=.86,aspect=45)
cb.set_label('整格平均开度 w / mm')
c.savefig(fig,'F3_original_geometry')
(REV/'evidence/geometry_gallery.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

# Load only definitions, bypassing the original script's automatic batch runner.
source=BASE/'make_production_figures.py'
code=source.read_text('utf-8').split("rep_only='--representatives-only'")[0]
code=code.replace("OUT=HERE/'outputs/main/figs'","OUT=Path("+repr(str(REV/'figures'))+")")
code=code.replace("EVID=HERE/'evidence'","EVID=Path("+repr(str(REV/'evidence'))+")")
code=code.replace('下T形','下T型').replace('上T形','上T型').replace('工字形','工字型')
ns={'__file__':str(source),'__name__':'revised_production_figures'}
exec(compile(code,str(source),'exec'),ns)
ns['final_cases']()
(REV/'evidence/revised_pressure_figures.json').write_text(json.dumps({'sources':ns['source_hashes'],'statistics':ns['stats'],'raw_values_unchanged':True},ensure_ascii=False,indent=2),encoding='utf-8')
print('Redrawn E2/E3, original fracture gallery and six-case pressure figure.')
