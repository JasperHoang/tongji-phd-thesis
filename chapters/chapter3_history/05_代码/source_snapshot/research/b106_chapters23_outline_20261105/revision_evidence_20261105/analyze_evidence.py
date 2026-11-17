from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
BASE=PROJECT/'research/b106_dual_sweetspot_20261104'
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
OUT=HERE/'data';OUT.mkdir(exist_ok=True)
TAB=BASE/'outputs/main/tables'
def dump(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
def main():
 d=pd.read_csv(TAB/'dual_134.csv');lay=pd.read_csv(TAB/'eng_layers_134.csv');lt=c.layers()
 lay=lay.merge(lt[['K','ss_class']],on='K',how='left',validate='many_to_one')
 lay['is_I_II']=lay.ss_class.isin(['Ⅰ','Ⅱ'])
 lay.to_csv(OUT/'support_by_layer.csv',index=False,encoding='utf-8-sig')
 shares=[]
 for cid,a in lay.groupby('case_id'):
  row={'case_id':cid}
  for z in ['p','part','un','f']:
   row[f'A_{z}_I_II_m2']=float(a.loc[a.is_I_II,f'A_{z}_m2'].sum())
   row[f'fraction_{z}_I_II']=row[f'A_{z}_I_II_m2']/a[f'A_{z}_m2'].sum()
  shares.append(row)
 d=d.merge(pd.DataFrame(shares),on='case_id',validate='one_to_one')
 d['P_p_plus_part']=d.P_A_p+d.P_A_part
 d.to_csv(OUT/'matching_extended134.csv',index=False,encoding='utf-8-sig')
 pops={'primary106':d.iloc[:106],'full134':d,'native85':d.iloc[:85],
       'primary_no_pressure':d.iloc[:106].loc[lambda v:~v.pressure_flag],
       'full_no_pressure':d.loc[~d.pressure_flag]}
 rows=[];sums={}
 for name,a in pops.items():
  optimal=a.nlargest(10,'Np_actual_m3');opt=optimal.Np_actual_m3.mean()
  for label,col in [('Pp','P_A_p'),('Pp+part','P_p_plus_part'),('Ap','A_p_m2'),('ginj','g_inj')]:
   b=a.sort_values([col,'case_id'],ascending=[False,True]).head(10)
   rows.append(dict(population=name,n=len(a),criterion=label,rho=float(spearmanr(a[col],a.Np_actual_m3).statistic),top10_hits=len(set(b.case_id)&set(optimal.case_id)),selected_mean_Np=float(b.Np_actual_m3.mean()),optimal_mean_Np=float(opt),regret=float(1-b.Np_actual_m3.mean()/opt),selected_cases=','.join(b.case_id)))
  z=lay[lay.case_id.isin(a.case_id)]
  sums[name]={'n':len(a),'pressure_n':int(a.pressure_flag.sum()),'cases':a.case_id.tolist(),
    'partial_I_II_area_m2':float(z.loc[z.is_I_II,'A_part_m2'].sum()),
    'partial_area_m2':float(z.A_part_m2.sum()),
    'partial_I_II_pooled_fraction':float(z.loc[z.is_I_II,'A_part_m2'].sum()/z.A_part_m2.sum()),
    'partial_I_II_median_fraction':float(a.fraction_part_I_II.median()),
    'effective_I_II_pooled_fraction':float(z.loc[z.is_I_II,'A_p_m2'].sum()/z.A_p_m2.sum()),
    'effective_I_II_median_fraction':float(a.fraction_p_I_II.median()),
    'fixed_threshold_dual_cases':a.loc[a.A_p_m2.ge(340.5)&a.g_c.ge(.1400734),'case_id'].tolist()}
 pd.DataFrame(rows).to_csv(OUT/'selection_extended.csv',index=False,encoding='utf-8-sig');dump('support_summary.json',sums)
 d.iloc[:106].nlargest(10,'Np_actual_m3').to_csv(OUT/'actual_top10.csv',index=False,encoding='utf-8-sig')
 comps=[]
 for p in sorted((BASE/'outputs/contrast/verification').glob('*_lambda1_comparison.json')):
  x=json.loads(p.read_text('utf-8'));r={'case_id':x['case_id'],'historical_scheme':x['historical_front_scheme'],'new_scheme':x['current_front_scheme']}
  for k,v in x['geometric_metrics']['historical'].items():
   r[k+'_old']=v;r[k+'_new']=x['geometric_metrics']['current_fixed_variant'][k];r[k+'_change_pct']=100*x['geometric_metrics']['relative_difference'][k]
  old=d.set_index('case_id').loc[r['case_id']].Np_actual_m3
  new=json.loads((BASE/f'outputs/contrast/production/lambda+1.0/{r["case_id"]}_s1_actual/summary.json').read_text('utf-8'))['report']['30d']['Np_sc_m3']
  r.update(Np_old=old,Np_new=new,Np_change_pct=100*(new/old-1));comps.append(r)
 pd.DataFrame(comps).to_csv(OUT/'lambda1_baseline_comparison.csv',index=False,encoding='utf-8-sig')
 # Count true, unrounded corner-grid surfaces against the common 0.5m centre lattice.
 sys.path.insert(0,str(PROJECT/'single_fracture'));from b106_geology import B106Geology,_horizontal_uv
 cfgpath=BASE/'outputs/contrast/configs/u020_lambda+1.0.json';cfg=json.loads(cfgpath.read_text('utf-8'));geo=B106Geology(cfg,cfgpath)
 rr=[]
 for x in np.arange(-120.,120.1,1.):
  ci=min(np.searchsorted(geo._intervals[:,1],x,side='right'),len(geo._columns)-1)
  cells=geo._g['corners_xyz_m'][geo._columns[ci]]
  u,v=_horizontal_uv(cells[0],np.array([geo.origin+x*geo.direction]))[0]
  weights=np.array([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v])
  bounds=cells[:,:4,2]@weights-geo.z_reference
  for k in range(42,136):
   depth=float(bounds[k-1]);nearest=round(depth/.5)*.5
   rr.append({'x_m':x,'lower_K':k,'interface_u_m':depth,'nearest_center_u_m':nearest,'distance_m':abs(depth-nearest),'aligned_1e_8':abs(depth-nearest)<1e-8})
 df=pd.DataFrame(rr);df.to_csv(OUT/'B106_layer_grid_alignment.csv',index=False,encoding='utf-8-sig')
 x0=df[df.x_m==0]
 dump('layer_grid_summary.json',{'sampling':'cell centre; top included, bottom excluded; exact boundary uses lower layer','tolerance_m':1e-8,'x0_internal_interfaces':len(x0),'x0_aligned':int(x0.aligned_1e_8.sum()),'x0_min_distance_m':float(x0.distance_m.min()),'all_x_sample_count':len(df),'all_x_aligned':int(df.aligned_1e_8.sum()),'unique_aligned_boundaries':df.loc[df.aligned_1e_8,'lower_K'].unique().tolist(),'x_range_m':[-120,120],'x_step_m':1,'physical_vertical_step_m':.5,'source_geometry_sha256':cfg['geology']['geometry_sha256']})
 print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(sums['primary106'],ensure_ascii=False));print((OUT/'layer_grid_summary.json').read_text('utf-8'))
if __name__=='__main__':main()
