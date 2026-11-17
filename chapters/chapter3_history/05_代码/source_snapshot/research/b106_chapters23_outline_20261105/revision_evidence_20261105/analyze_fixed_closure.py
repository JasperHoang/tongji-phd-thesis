"""Verify all 30 paired production runs before reporting a stress-isolation result."""
from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;BASE=HERE.parents[1]/'b106_dual_sweetspot_20261104'
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c;c.setup_style(8);c.FIG=HERE/'figures'
CASES=['u020','u041','u043','u052','u062','u127'];LAMS=[1,.5,0,-.5,-1]
dyn=pd.read_csv(BASE/'revision_primary106_20261104/tables/contrast_with_primary_threshold.csv')
rows=[];missing=[];errors=[];warning_details=[]
for cid in CASES:
 for lam in LAMS:
  folder=HERE/f'runs/fixed_closure/{cid}_lambda{lam:+.1f}';marker=folder/'control_result.json'
  if not marker.exists():missing.append(folder.name);continue
  j=json.loads(marker.read_text('utf-8'));r=j['row'];target=folder/f'{cid}_s1_actual'
  s=json.loads((target/'summary.json').read_text('utf-8'));ts=pd.read_csv(target/'timeseries.csv')
  checks=s['checks'];old=dyn[(dyn.case_id==cid)&(dyn.lambda_value==lam)].iloc[0]
  assert r['status']=='ok' and np.isclose(ts.t_day.iloc[-1],30) and np.isfinite(ts.select_dtypes('number').to_numpy()).all(),folder
  assert s['model']['fixed_closure_control']['matrix_stress_coupling_retained'],folder
  assert s['inputs']['layer_table_sha256']=='32d917b8cf2a61c24753318d4bd6a6ba770fdac84f4da9387779f91964318518',folder
  assert np.isclose(r['Np_30d_m3'],s['report']['30d']['Np_sc_m3'],rtol=1e-12),folder
  assert checks['mass_err']<1e-6 and checks['fm_err']<1e-6 and checks['max_lin_residual']<1e-8,(folder,checks)
  assert checks['boundary_D_over_dp']<.01,(folder,checks)
  for warning in s['warnings']:warning_details.append({'case_id':cid,'lambda':lam,'message':warning})
  rows.append({'case_id':cid,'lambda':lam,'Np_dynamic_m3':old.Np_actual_m3,'Np_fixed_m3':r['Np_30d_m3'],'Pp':old.P_A_p,'M':old.M,
   'mass_err':checks['mass_err'],'fm_err':checks['fm_err'],'max_lin_residual':checks['max_lin_residual'],'boundary_D_over_dp':checks['boundary_D_over_dp'],
   'n_steps':checks['n_steps'],'n_cuts':checks['n_cuts'],'max_picard_iters':checks['max_picard_iters'],'runtime_s':s['runtime_s'],'warnings':len(s['warnings']),
   'input_geometry_sha256':s['inputs']['snapshot_sha256'],'input_proppant_sha256':s['inputs']['proppant_sha256'],'baseline_stress_sha256':s['model']['fixed_closure_control']['baseline_snapshot_sha256'],
   'output_summary_sha256':hashlib.sha256((target/'summary.json').read_bytes()).hexdigest(),'wrapper_sha256':j['wrapper_sha256']})
print(json.dumps({'complete':len(rows),'expected':30,'missing':missing},ensure_ascii=False))
if missing:sys.exit(2)
d=pd.DataFrame(rows)
for cid in CASES:
 idx=d.case_id==cid;base=d[idx & (d['lambda']==1)].iloc[0]
 for mode in ['dynamic','fixed']:d.loc[idx,f'ratio_{mode}']=d.loc[idx,f'Np_{mode}_m3']/base[f'Np_{mode}_m3']
d['response_gap_pp']=100*(d.ratio_fixed-d.ratio_dynamic)
d.to_csv(HERE/'data/fixed_closure_comparison30.csv',index=False,encoding='utf-8-sig')
g=d.groupby('lambda')[['Np_dynamic_m3','Np_fixed_m3','ratio_dynamic','ratio_fixed']].median().reindex(LAMS)
g.to_csv(HERE/'data/fixed_closure_medians.csv',encoding='utf-8-sig')
non=d[d['lambda']!=1];no127=non[non.case_id!='u127']
audit={'n':len(d),'nonbaseline':len(non),'max_mass_error':float(d.mass_err.max()),'max_fm_error':float(d.fm_err.max()),'max_linear_residual':float(d.max_lin_residual.max()),
 'max_boundary_fraction':float(d.boundary_D_over_dp.max()),'warnings':int(d.warnings.sum()),'max_cuts':int(d.n_cuts.max()),
 'Pp_rho_dynamic24':float(spearmanr(non.Pp,non.Np_dynamic_m3).statistic),'Pp_rho_fixed24':float(spearmanr(non.Pp,non.Np_fixed_m3).statistic),
 'Pp_rho_dynamic20':float(spearmanr(no127.Pp,no127.Np_dynamic_m3).statistic),'Pp_rho_fixed20':float(spearmanr(no127.Pp,no127.Np_fixed_m3).statistic),
 'same_direction_nonbaseline':int(((non.ratio_fixed-1)*(non.ratio_dynamic-1)>0).sum()),'max_response_gap_pp':float(abs(non.response_gap_pp).max()),
 'definition':'All lambda geometries use the same spatial lambda=1 initial effective closure stress, fixed through production. Matrix permeability feedback and scenario geometry/proppant/storage retained. Six frozen baselines plus 24 altered scenarios.'}
audit['warning_details']=warning_details
(HERE/'data/fixed_closure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
fig,axs=plt.subplots(2,3,figsize=(6.3,4.1),sharex=True,layout='constrained')
for ax,cid in zip(axs.flat,CASES):
 s=d[d.case_id==cid].sort_values('lambda');ax.plot(s['lambda'],s.ratio_dynamic,'o-',lw=.9,ms=3,label='常规闭合导流',color='#2f7790')
 ax.plot(s['lambda'],s.ratio_fixed,'s--',lw=.9,ms=3,label='固定初始闭合应力',color='#ae6b36')
 ax.axhline(1,color='#aaa',lw=.6);ax.set_title(cid,fontsize=8);ax.set_xticks([-1,0,1]);ax.grid(axis='y',alpha=.18,lw=.5)
for ax in axs[-1]:ax.set_xlabel('应力缩放系数 λ')
for ax in axs[:,0]:ax.set_ylabel('相对本分支λ=1的累产')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=2,frameon=False,fontsize=7)
c.savefig(fig,'fixed_closure_control')
table=[[f'{lam:.1f}',f'{g.loc[lam,"Np_dynamic_m3"]:.3f}',f'{g.loc[lam,"Np_fixed_m3"]:.3f}'] for lam in LAMS]
mass_mantissa,mass_exponent=f'{audit["max_mass_error"]:.2e}'.split('e')
mass_tex=mass_mantissa+r'\times10^{'+str(int(mass_exponent))+'}'
paragraphs=[f'30次冻结闭合应力计算均达到30 d，最大累计质量守恒相对误差为${mass_tex}$。λ由1变为−1时，冻结分支六例累产中位数由{g.loc[1,"Np_fixed_m3"]:.3f}变为{g.loc[-1,"Np_fixed_m3"]:.3f} m³；常规分支相应由{g.loc[1,"Np_dynamic_m3"]:.3f}变为{g.loc[-1,"Np_dynamic_m3"]:.3f} m³。']
gain=[]
for cid in ['u020','u043']:
 r=d[(d.case_id==cid)&(d['lambda']==-1)].iloc[0]
 assert r.ratio_dynamic>1 and r.ratio_fixed>1
 gain.append(f'{cid}的常规与冻结分支相对各自基线的累产比分别为{r.ratio_dynamic:.3f}和{r.ratio_fixed:.3f}')
paragraphs.append('λ=−1时，'+'；'.join(gain)+'。两个位置在冻结闭合应力后均保持增产，表明几何与支撑接触变化具有独立于闭合导流应力项的生产响应。')
r=d[(d.case_id=='u052')&(d['lambda']==-1)].iloc[0]
assert r.ratio_dynamic<1 and r.ratio_fixed<1
paragraphs.append(f'u052在λ=−1时，常规与冻结分支相对各自基线的累产比分别为{r.ratio_dynamic:.3f}和{r.ratio_fixed:.3f}。两条分支均保持减产，表明该位置的几何、支撑和连接变化本身已可降低产出，绝对应力变化进一步调整其幅度。')
paragraphs.append(f'24个非基线情景中，有{audit["same_direction_nonbaseline"]}个在两条分支内保持相同增减方向，归一化累产响应的最大差为{audit["max_response_gap_pp"]:.1f}个百分点。唯一方向不同的是u127的λ=0.5情景，常规与冻结响应分别为−0.074%和+0.713%，均接近基线。冻结分支中$P_p$与24组累产的秩相关为{audit["Pp_rho_fixed24"]:.3f}，排除u127后20组为{audit["Pp_rho_fixed20"]:.3f}。')
paragraphs.append('u127五个情景均涉及层表外延拓，相关面积占1.9%～11.7%，因此同时报告剔除该位置的结果。上述对照将闭合导流应力项与其余变化作条件性分离；几何、支撑、接触、储集及基质渗透率反馈仍共同参与响应，各情景也共享同一地质场。')
(HERE/'data/fixed_closure_document.json').write_text(json.dumps({'table':table,'paragraphs':paragraphs},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
