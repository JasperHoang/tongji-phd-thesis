from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent;B=R.parent;RES=B/'fracture_stress_path_research_20261105'
e=pd.read_csv(RES/'terminal_metrics.csv');e=e[e.scope=='pay_all'].sort_values(['contrast_MPa','angle_deg']).copy()
h=pd.read_csv(RES/'case_cluster_history.csv');h=h[h.scope=='pay_all'];h0=h[h.day==0].set_index('case_id')
e['b0_mm']=e.case_id.map(h0.b_m_mean)*1000;e['recovery_area_m2']=e.area_m2*e.recovery_area_fraction
g=pd.read_csv(B/'stress_zone_analysis_20260913/growth_pressure_overlap.csv');g=g[g.day==365]
e=e.merge(g,on=['case_id','contrast_MPa','angle_deg','day'],validate='one_to_one');e.to_csv(R/'contrast_comparison.csv',index=False,encoding='utf-8-sig')
cols=['angle_deg','b0_mm','area_m2','recovery_area_m2','recovery_area_fraction','normal_recovery_mean_candidates_MPa','kappa_integral','delta_total_MPa','delta_effective_MPa','conductivity_retention','floor_area_fraction','pressure_depletion_area_m2','Shmin_growth_area_m2','SHmax_growth_area_m2']
for d,v in e.groupby('contrast_MPa'):
    print('CONTRAST',d);print(v[cols].round(4).to_string(index=False))
    late=h[(h.contrast_MPa==d)&(h.day.isin([180,365]))].pivot(index='angle_deg',columns='day',values='Sn_MPa_mean')
    print('late_mean_delta', (late[365]-late[180]).round(5).to_dict())
bound=[];sns=[]
for p in (RES/'data').glob('*_native_faces.npz'):
    z=np.load(p);xyz=z['vertices'];bound.append((xyz.reshape(-1,3).min(0),xyz.reshape(-1,3).max(0)));sns.extend([z['Sn_MPa'][-1].min(),z['Sn_MPa'][-1].max()])
print('XYZ',np.array([x[0] for x in bound]).min(0),np.array([x[1] for x in bound]).max(0));print('SN',min(sns),max(sns))
