"""Portable reconstruction from packaged fields. No production fitting in Pp."""
from pathlib import Path
import json, os, sys, hashlib, platform
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'04_数据'
OUT=ROOT/'07_核验与来源/复算结果';OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'05_代码/source_snapshot/research'
os.environ.update(B106_PROJECT=str(ROOT),DSS_LAYER_TABLE=str(DATA/'geology/layer_table_G1.csv'),DSS_SWEETSPOT_CSV=str(DATA/'geology/B106_layers_sweetspot.csv'),DSS_PROPPANT_DIR=str(DATA/'proppant134'),DSS_COUPLED_DIR=str(DATA/'production134'),DSS_GEO_DIR=str(DATA/'standard_fracture158'),DSS_OUT=str(OUT))
sys.path.insert(0,str(SRC/'b106_dual_sweetspot_20261104/working_scripts/dss_scripts'))
import dss_common as c
from s1_eng_metrics import metrics
from s4_match_dual import weighted_quantile, blocked_prediction
sys.path.insert(0,str(SRC/'b106_productivity_20261027'))
from layer_props import load_layer_table, row_properties
from config import Config

report={'algorithm':'four-neighbor support components; 25-point thickness integral; no fit to Np in Pp','checks':{},'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__}}
def check(name,a,b,rtol=1e-10,atol=2e-8):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
 ok=bool(np.allclose(a,b,rtol=rtol,atol=atol,equal_nan=True))
 report['checks'][name]={'passed':ok,'max_abs_error':float(np.nanmax(np.abs(a-b))) if a.size else 0.0}
 if not ok:raise AssertionError(name)
def save(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
 lt=c.layers();ref=pd.read_csv(DATA/'revision_evidence/matching_extended134.csv').sort_values('case_id').reset_index(drop=True)
 eng=[];layers=[]
 for cid in ref.case_id:
  m,l=metrics(cid,lt);eng.append(m);layers.append(l)
 eng=pd.DataFrame(eng);lay=pd.concat(layers,ignore_index=True)
 numeric=[k for k in eng if k in ref and pd.api.types.is_numeric_dtype(eng[k])]
 check('134 support field metrics',eng[numeric],ref[numeric])
 assert (eng.propped_class.values==ref.propped_class.values).all()
 report['checks']['four_neighbor_classification']={'passed':True,'counts':eng.propped_class.value_counts().to_dict()}
 oldlay=pd.read_csv(DATA/'tables_full134/eng_layers_134.csv').sort_values(['case_id','K']).reset_index(drop=True)
 lay=lay.sort_values(['case_id','K']).reset_index(drop=True)
 area_cols=[k for k in lay if k.startswith('A_')]
 assert lay[['case_id','K']].equals(oldlay[['case_id','K']])
 check('all layer overlap areas',lay[area_cols],oldlay[area_cols])
 gp=pd.read_csv(DATA/'standard_fracture158/geo_profile.csv');gp=gp[gp.status=='ok'].sort_values('MD_m')
 assert len(gp)==158 and gp.MD_m.is_unique
 gc='g_30d_m3_per_m2' if 'g_30d_m3_per_m2' in gp else 'g_end_m3_per_m2'
 g=lambda z:np.interp(z,gp.MD_m,gp[gc])
 lt['g_K']=[np.trapezoid(g(z:=np.linspace(r.top_MD_m,r.bot_MD_m,25)),z)/(r.bot_MD_m-r.top_MD_m) for r in lt.itertuples()]
 lay=lay.merge(lt[['K','g_K','ss_class']],on='K',how='left',validate='many_to_one')
 ext=lay.K<0;lay.loc[ext,'g_K']=g(lay.loc[ext,'g_sample_MD_m'])
 assert np.isfinite(lay.g_K).all()
 for a in area_cols:lay['P_'+a[:-3]]=lay[a]*lay.g_K
 pots=lay.groupby('case_id')[[k for k in lay if k.startswith('P_A_')]].sum()
 d=eng.merge(pots,left_on='case_id',right_index=True,validate='one_to_one')
 d['g_inj']=g(d.inj_MD_m);d['g_c']=d.P_A_p/d.A_p_m2;d['M']=d.g_c/d.g_inj
 d['P_p_plus_part']=d.P_A_p+d.P_A_part
 check('Pp layer sums',d.P_A_p,ref.P_A_p);check('Pp+part layer sums',d.P_p_plus_part,ref.P_p_plus_part)
 # CSV round-trip and interpolation differences are amplified when g_inj is tiny.
 check('g_c and M',d[['g_c','M']],ref[['g_c','M']],rtol=1e-8)
 # Actual production is read only AFTER the indicators are constructed.
 d=d.merge(ref[['case_id','pressure_flag','t_screenout_s']],on='case_id',validate='one_to_one')
 for mode,col in [('actual','Np_actual_m3'),('infinite','Np_infinite_m3')]:
  d[col]=[json.loads((DATA/f'production134/{cid}_s1_{mode}/summary.json').read_text('utf-8'))['report']['30d']['Np_sc_m3'] for cid in d.case_id]
  check(f'{mode} production 134 summaries',d[col],ref[col])
 d['eta_C']=d.Np_actual_m3/d.Np_infinite_m3
 background=lt[lt.K>=41];G=weighted_quantile(background.g_K.to_numpy(),(background.bot_MD_m-background.top_MD_m).to_numpy(),2/3)
 nativebad=set(lay.loc[((lay.K>=133)|(lay.K<0))&(lay.A_f_m2>0),'case_id'])
 pops={'primary106':d[d.case_id<='u105'],'full134':d,'native85':d[~d.case_id.isin(nativebad)],'primary_no_pressure':d[(d.case_id<='u105')&~d.pressure_flag],'full_no_pressure':d[~d.pressure_flag]}
 result=[];thresholds=[]
 for name,a0 in pops.items():
  a=a0.copy();E=float(a.A_p_m2.quantile(2/3))
  eh=a.A_p_m2.ge(E)&a.t_screenout_s.isna();gh=a.g_c.ge(G)
  a['E_threshold_m2']=E;a['G_threshold']=G
  a['classification']=np.select([eh&gh,eh&~gh,~eh&gh],['双甜点','工程甜点','接触地质甜点'],'双非')
  save(a,name+'_matching.csv')
  thresholds.append({'population':name,'n':len(a),'E_m2':E,'G_m3_per_m2':G,'dual_cases':','.join(a.loc[eh&gh,'case_id']),'dual_n':int((eh&gh).sum())})
  optimum=a.sort_values(['Np_actual_m3','case_id'],ascending=[False,True]).head(10)
  for label,col in [('Pp','P_A_p'),('Pp+part','P_p_plus_part'),('Ap','A_p_m2'),('ginj','g_inj')]:
   top=a.sort_values([col,'case_id'],ascending=[False,True]).head(10);avg=top.Np_actual_m3.mean();opt=optimum.Np_actual_m3.mean()
   result.append({'population':name,'n':len(a),'criterion':label,'rho':spearmanr(a[col],a.Np_actual_m3).statistic,'top10_hits':len(set(top.case_id)&set(optimum.case_id)),'selected_mean_Np':avg,'optimal_mean_Np':opt,'regret':1-avg/opt,'selected_cases':','.join(top.case_id)})
 sel=pd.DataFrame(result);old=pd.read_csv(DATA/'revision_evidence/selection_extended.csv')
 keys=['population','criterion'];sm=sel.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
 for k in ['rho','top10_hits','selected_mean_Np','optimal_mean_Np','regret']:check('selection '+k,sm[k+'_new'],sm[k+'_old'])
 assert (sm.selected_cases_new==sm.selected_cases_old).all()
 check('geology threshold',[G],[json.loads((DATA/'tables_full134/dual_fit.json').read_text('utf-8'))['G_th_m3_per_m2']])
 assert thresholds[0]['dual_cases']=='u071,u072,u073' and thresholds[1]['dual_n']==0
 save(sel,'selection_comparison.csv');save(pd.DataFrame(thresholds),'thresholds_by_population.csv');save(lt,'geology_layer_gK.csv');save(lay,'layer_contact_recomputed.csv')
 # Direct cumulative exchange: all 134 fields, support classification, exact original layer weights.
 tab=load_layer_table(Config(),DATA/'geology/layer_table_G1.csv');ss=lt.set_index('K').ss_class
 good=np.array([ss.get(k,'') in ('Ⅰ','Ⅱ') for k in tab.K]);flow=[]
 for cid in d.case_id:
  path=DATA/f'production134/{cid}_s1_actual';meta=json.loads((path/'summary.json').read_text('utf-8'))
  with np.load(path/'fields.npz',allow_pickle=False) as z:
   rp=row_properties(tab,z['md_top'],z['md_bot']);kr=z['pl3d_row']+meta['model']['grid']['kz0'];q=z['Qfm_half_m3'];zone=z['zone'];gf=rp.w_kh[kr][:,good].sum(1)
   for zid,name in [(2,'effective'),(1,'partial'),(0,'unpropped')]:
    mask=zone==zid;flow.append({'case_id':cid,'zone':name,'Q_half':float(q[mask].sum()),'Q_I_II_half':float((q[mask]*gf[mask]).sum())})
 fl=pd.DataFrame(flow);oldflow=pd.read_csv(DATA/'revision_evidence/support_layer_flow.csv')
 fm=fl.merge(oldflow,on=['case_id','zone'],suffixes=('_new','_old'),validate='one_to_one')
 check('134 direct cumulative exchange',fm[['Q_half_new','Q_I_II_half_new']],fm[['Q_half_old','Q_I_II_half_old']])
 pooled=fl[fl.case_id<='u105'].groupby('zone')[['Q_half','Q_I_II_half']].sum()
 pooled['I_II_fraction_within_zone']=pooled.Q_I_II_half/pooled.Q_half;pooled['fraction_of_all_flow']=pooled.Q_half/pooled.Q_half.sum()
 save(pooled.reset_index(),'support_direct_inflow_primary.csv')
 area=lay[lay.case_id<='u105'].copy(); goodarea=area.ss_class.isin(['Ⅰ','Ⅱ'])
 report['primary_area_shares']={z:float(area.loc[goodarea,f'A_{z}_m2'].sum()/area[f'A_{z}_m2'].sum()) for z in ('p','part','un')}
 # Paired stress control, normalise each branch by its own lambda=1 baseline.
 ctrl=pd.read_csv(DATA/'revision_evidence/fixed_closure_comparison30.csv')
 fixed_paths=list((DATA/'controls/fixed_closure30').rglob('summary.json'))
 # Use preserved table lambda values with explicit column access (keyword-safe).
 for _,r in ctrl.iterrows():
  dyn=DATA/f'controls/stress_dynamic30/lambda{r["lambda"]:+.1f}/{r.case_id}_s1_actual/summary.json'
  assert dyn.exists(),dyn
  val=json.loads(dyn.read_text('utf-8'))['report']['30d']['Np_sc_m3']
  check(f'dynamic {r.case_id} lambda {r["lambda"]}',[val],[r.Np_dynamic_m3])
  found=[p for p in fixed_paths if hashlib.sha256(p.read_bytes()).hexdigest()==r.output_summary_sha256]
  assert len(found)==1
  fv=json.loads(found[0].read_text('utf-8'))['report']['30d']['Np_sc_m3']
  check(f'fixed {r.case_id} lambda {r["lambda"]}',[fv],[r.Np_fixed_m3])
 non=ctrl[ctrl['lambda']!=1];report['fixed_closure']={'n':len(ctrl),'n_nonbaseline':len(non),'same_direction':int(((non.ratio_dynamic-1)*(non.ratio_fixed-1)>0).sum()),'max_gap_pp':float(non.response_gap_pp.abs().max())}
 report['thresholds']=thresholds;report['passed']=True
 (OUT/'recheck_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 # Link every candidate to actual source arrays and separate population flags.
 index=d[['case_id','inj_MD_m','A_p_m2','g_c','P_A_p','P_p_plus_part','Np_actual_m3','Np_infinite_m3','eta_C','pressure_flag']].copy()
 index['primary106']=index.case_id<='u105';index['native85']=~index.case_id.isin(nativebad)
 for name,pattern in [('PL3D','pl3d_final134/{cid}_90s.npz'),('proppant','proppant134/fields/{cid}_s1.npz'),('production_fields','production134/{cid}_s1_actual/fields.npz')]:index[name]=['04_数据/'+pattern.format(cid=cid) for cid in index.case_id]
 save(index,'case_index134.csv')
 print(json.dumps({'passed':True,'checks':len(report['checks']),'primary_dual':thresholds[0]['dual_cases'],'G':G,'out':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()
