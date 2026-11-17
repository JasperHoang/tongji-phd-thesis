"""Redraw plots from source arrays; never alter the physical arrays or prior figures."""
from pathlib import Path
import os,sys,json,ast,inspect,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,PathPatch
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[2];BASE=PROJECT/'research/b106_dual_sweetspot_20261104'
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
os.environ.update(B106_PKG=str(PROJECT),B106_FIGDIR=str(FIG),B106_DATADIR=str(HERE/'data'))
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c,make_figs as mf
c.setup_style(8);c.FIG=FIG

def execdefs(path,names,replacements=()):
 code=path.read_text('utf-8')
 for a,b in replacements:code=code.replace(a,b)
 tr=ast.parse(code);body=[n for n in tr.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign)) or isinstance(n,ast.FunctionDef) and n.name in names]
 ns={'__file__':str(path),'__name__':'redraw'};exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns);return ns

def existing():
 path=BASE/'extra_engineering_figures.py'
 ns=execdefs(path,['workflow','geometric_metrics'],[("cmap='Oranges'","cmap='viridis'"),
  ("for name,ks in [('U',(41,51)),('B',(52,62)),('D',(63,73))]:","for name,ks in []:"),
  ('逐层匹配：接触产能势与空间叠合\\n近井接触单列，非负拟合 + 深度分块检验','主要匹配指标：$P_p=\\\\sum_K A_{p,K}g_K$\\n106例主样本 · 连续排序与阈值敏感性'),
  ('实际缝形的三维产能\\n用于验证与条件排序','实际缝形三维产能与逐格入流\\n检验排序和供液贡献'),
  ("arrow((.25,.115),(.30,.165));arrow((.70,.17),(.75,.12))","ax.annotate('',xy=(.30,.165),xytext=(.25,.115),arrowprops={'arrowstyle':'->','lw':.8,'linestyle':'--','color':'#566473'});ax.text(.19,.14,'检验',fontsize=7);arrow((.70,.17),(.75,.12))")])
 ns['c'].FIG=FIG;ns['workflow']();ns['geometric_metrics']()
 code=inspect.getsource(mf.fig_E3).replace('支撑效率','有效支撑面积比').replace('\\\\eta_p','f_p')
 exec(compile(code,'<E3 redrawn>','exec'),mf.__dict__);mf.fig_E3()
 # The plotting mask used for production excluded small/closed widths. Display the actual
 # stored whole-cell width everywhere inside the front, including true zero widths.
 cases=[('u020','下T型'),('u041','上T型'),('u043','工字型'),('u052','基础扩展（长条）'),('u062','工字型'),('u127','基础扩展（近圆）')]
 fig,axs=plt.subplots(3,2,figsize=(6.3,6),sharex=True,sharey=True,layout='compressed')
 audit=[]
 for i,(ax,(cid,label)) in enumerate(zip(axs.flat,cases)):
  p=c.load_proppant(cid);seg=p['front'].copy();seg[:,[1,3]]-=p['us'];fp=mf._geom.front_path(seg)
  im=ax.pcolormesh(p['x'],p['u']-p['us'],p['w']*1e3,shading='nearest',cmap='viridis',vmin=0,vmax=3,rasterized=True)
  clip=PathPatch(fp,facecolor='none',edgecolor='none');ax.add_patch(clip);im.set_clip_path(clip)
  ax.add_patch(PathPatch(fp,facecolor='none',edgecolor='#252525',lw=.6));ax.plot(p['xs'],0,'o',ms=3,mfc='white',mec='k',mew=.6)
  tag=cid+('*' if cid=='u062' else '†' if cid=='u127' else '')
  ax.set(xlim=(-60,60),ylim=(35,-35),aspect='equal',xticks=[-50,0,50],yticks=[-20,0,20]);ax.set_title(f'({chr(97+i)}) {label} {tag}',fontsize=7.5)
  audit.append({'case_id':cid,'display_excluded_cells_restored':int((~p['frac']&(p['w']>0)).sum()),'w_sha256':hashlib.sha256(p['w'].tobytes()).hexdigest()})
 for ax in axs[:,0]:ax.set_ylabel('相对注入深度 z / m')
 for ax in axs[-1]:ax.set_xlabel('水平位置 x / m')
 fig.colorbar(im,ax=axs,orientation='horizontal',pad=.025,shrink=.86,aspect=45,label='整格平均开度 w / mm');c.savefig(fig,'F3_original_geometry')
 (HERE/'data/figure_display_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 # Two panels retain information not already plotted in the landscape length/height scan.
 d=pd.read_csv(PROJECT/'research/b106_chapter2_coupled_revision_20261102/evidence/all_134_verified.csv')
 print('geometry columns',d.columns.tolist())
 area=d['A_front_m2'] if 'A_front_m2' in d else d['area_m2']
 vol=d['V_m3'] if 'V_m3' in d else d['volume_m3']
 fig,axs=plt.subplots(2,1,figsize=(6.3,3.5),sharex=True,layout='constrained')
 axs[0].plot(d.MD_m,area,color='#397f92');axs[0].set(ylabel='单面几何面积 / m²',title='(a) 裂缝面积')
 axs[1].plot(d.MD_m,vol/area*1000,color='#397f92',label='面平均开度');axs[1].plot(d.MD_m,d.w_max_mm,color='#b64b39',label='最大整格平均开度')
 axs[1].set(ylabel='开度 / mm',xlabel='注入测深 MD / m',title='(b) 开度响应');axs[1].legend(frameon=False,loc='lower center',bbox_to_anchor=(.68,1.01),ncol=2,fontsize=7)
 c.savefig(fig,'geometry_response')
 # Full-depth proppant sensitivity uses already computed tables.
 rows=pd.read_csv(c.TAB/'engineering_three_schemes.csv');fig,axs=plt.subplots(2,1,figsize=(6.3,3.8),sharex=True,layout='constrained')
 for k,col,label in [(0,'#2976b5',r'0.15 mm，$\varphi_p$ = 0.03'),(1,'#ae4437',r'0.15 mm，$\varphi_p$ = 0.06'),(2,'#725f9c',r'0.30 mm，$\varphi_p$ = 0.03')]:
  s=rows[rows.scheme_index==k].sort_values('inj_MD_m');axs[0].plot(s.inj_MD_m,s.A_p_m2,color=col,label=label,lw=.9);axs[1].plot(s.inj_MD_m,100*s.eta_p,color=col,lw=.9)
 axs[0].legend(ncol=3,fontsize=6.6,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.02));axs[0].set_ylabel('有效支撑面积 / m²');axs[1].set(ylabel='有效支撑面积比 / %',xlabel='注入测深 MD / m');c.savefig(fig,'E4_proppant_sensitivity')
 # Reference location map, with the new chapter-2 figure numbering.
 folder=BASE/'working_scripts/b106_ch2_tools/figures';sys.path.insert(0,str(folder));import b106_common as bc;bc.FIGDIR=FIG
 p=folder/'fig_map.py';code=p.read_text('utf-8').replace('图2.5a','图2.4a');exec(compile(code,str(p),'exec'),{'__file__':str(p),'__name__':'redraw_map'})
 # Keep the user's mechanics schematic but make its conservation law applicable to both models.
 schematic()
 # Existing lambda figure only needs its misleading panel title corrected.
 p=BASE/'revision_primary106_20261104/make_revision_figures.py';ns=execdefs(p,['main'],[('(b) 接触位置相对注入层的变化','(b) 匹配系数响应')])
 ns['c'].FIG=FIG
 # Save just X1 while rebuilding from original verified tables in memory.
 save=ns['save'];ns['save']=lambda fig,name:save(fig,name) if name=='X1_contrast_shift' else plt.close(fig);ns['main']()
 # Pp+part is compared under exactly the same candidate population as Pp.
 old=pd.read_csv(BASE/'revision_primary106_20261104/tables/selection_comparison.csv');old=old[(old.population=='primary106')&~old.criterion.str.startswith('四项')]
 ext=pd.read_csv(HERE/'data/selection_extended.csv');ex=ext[(ext.population=='primary106')&(ext.criterion=='Pp+part')].iloc[0]
 vals=list(zip(old.criterion,old.top10_hits,old.relative_regret));vals.append(('支撑+部分单层接触产能势',ex.top10_hits,ex.regret))
 fig,axes=plt.subplots(1,2,figsize=(6.3,3.1),sharey=True,layout='constrained')
 for ax,j,title,xlab in [(axes[0],1,'(a) 实际前10重合数','重合位置数'),(axes[1],2,'(b) 所选平均累产差距','相对差距 / %')]:
  v=np.array([r[j] for r in vals])*(100 if j==2 else 1);ax.barh(range(5),v,color=['#9ca3ad','#33865a','#e5a431','#7964a7','#4a8ca9'])
  for i,vv in enumerate(v):ax.text(vv+.15,i,f'{vv:.1f}' if j==2 else f'{vv:.0f}',va='center',fontsize=7)
  ax.set(title=title,xlabel=xlab,xlim=(0,10 if j==1 else 52))
 axes[0].set_yticks(range(5),[r[0] for r in vals]);axes[0].invert_yaxis();c.savefig(fig,'D4_selection_compare_extended')

def terminology():
 code=inspect.getsource(mf.fig_G2).replace('产能地质甜点（g 三分位）','地质供液分级（g 三分位）').replace('(b) 静态品质与产能地质甜点','(b) 静态属性与标准缝供液')
 exec(compile(code,'<G2 terminology>','exec'),mf.__dict__);mf.fig_G2()

def schematic():
 folder=BASE/'working_scripts/b106_ch2_tools/figures';sys.path.insert(0,str(folder));import b106_common as bc;bc.FIGDIR=FIG
 p=folder/'fig_pl3d_schematic.py'
 code=p.read_text('utf-8').replace('法向应力','闭合应力').replace('（PyFrac-PL3D）','（PL3D）').replace('（本章 $C_L=0$）','；$C_L$').replace('质量守恒（无滤失）','质量守恒').replace('"低应力层"','"低闭合\\n应力层"')
 code=code.replace(r'\nabla\cdot\mathbf{q}=Q(t)',r'\nabla\cdot\mathbf{q}+q_l=Q(t)').replace(r'\int_\Omega \dfrac{w',r'\mathrm{f.p.}\!\int_\Omega \dfrac{w').replace(r'V_f^{n+1}-V_f^{n}=\int_{t^n}^{t^{n+1}} Q\,\mathrm{d}t',r'\Delta V_f+\Delta V_l=\int_{t^n}^{t^{n+1}} Q\,\mathrm{d}t')
 code=code.replace('img = gaussian_filter(img, (4, 10))','noise = gaussian_filter(rng.standard_normal((300,400)), (4,10))\nnoise = (noise-noise.mean())/noise.std()\nimg = prof[:,None] + 0.10*noise')
 code=code.replace('t = np.linspace(0, 2 * np.pi, 400)','axA.axhline(2.6,color="white",ls="--",lw=.6)\naxA.axhline(-2.6,color="white",ls="--",lw=.6)\nt = np.linspace(0, 2 * np.pi, 400)')
 code=code.replace('((8.6, -4.4), (8.6, -3.2)', '((8.6, -3.2), (8.6, -4.4)').replace('axA.text(8.45, -3.0, "u↑"','axA.text(8.25, -4.85, "u↓"').replace('arrowstyle="<-", lw=0.6','arrowstyle="->", lw=0.6')
 code=code.replace('print("ok")','fig.savefig(c.FIGDIR / "fig2_6_pl3d_schematic.pdf", bbox_inches="tight")\nprint("schematic redrawn")')
 exec(compile(code,str(p),'exec'),{'__file__':str(p),'__name__':'redraw_schematic'})

def overview():
 p=PROJECT/'research/b106_chapter2_coupled_revision_20261102/prepare_depth_overview.py';code=p.read_text('utf-8')
 code=code.replace("CLEAN_FIGURES = '--clean-figures' in sys.argv","CLEAN_FIGURES = True").replace("OUT = HERE / ('figures_clean' if CLEAN_FIGURES else 'figures')",'OUT = Path('+repr(str(FIG))+')')
 code=code.replace("CMAP = plt.get_cmap('jet')","CMAP = plt.get_cmap('viridis')\nprofiles.CMAP = CMAP")
 # Send diagnostics to this revision, leaving the earlier figure/evidence files untouched.
 code=code.replace("HERE/'evidence'/",'Path('+repr(str(HERE/'data'))+')/')
 exec(compile(code,str(p),'exec'),{'__file__':str(p),'__name__':'redraw_overview'})

if __name__=='__main__':
 if '--overview' in sys.argv:overview()
 elif '--schematic' in sys.argv:schematic()
 elif '--terms' in sys.argv:terminology()
 else:existing()
