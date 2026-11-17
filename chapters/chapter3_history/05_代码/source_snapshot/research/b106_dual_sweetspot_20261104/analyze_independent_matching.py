"""Engineering-geology overlap without actual-fracture production outcomes.

This can be evaluated before the full production scan finishes. It is a
definition check, not a production validation or prospective preregistration.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import task_env
task_env.setup()
import dss_common as c

def main():
    E=pd.read_csv(c.TAB/'eng_134.csv');A=pd.read_csv(c.TAB/'eng_layers_134.csv')
    gp=pd.read_csv(c.TAB/'geo_profile_used.csv');layers=c.layers()
    assert len(E)==134 and len(gp)==158 and not E.case_id.duplicated().any()
    g=lambda md:np.interp(md,gp.MD_m,gp.g)
    gk={x.K:float(np.trapezoid(g(np.linspace(x.top_MD_m,x.bot_MD_m,25)),np.linspace(x.top_MD_m,x.bot_MD_m,25))/(x.bot_MD_m-x.top_MD_m)) for x in layers.itertuples()}
    A['g']=A.K.map(gk);ext=A.K<0;A.loc[ext,'g']=g(A.loc[ext,'g_sample_MD_m']);assert A.g.notna().all()
    A['P_p']=A.A_p_m2*A.g;P=A.groupby('case_id').P_p.sum()
    D=E[['case_id','inj_MD_m','A_p_m2','inj_class']].copy()
    D['P_p']=D.case_id.map(P);D['g_c']=D.P_p/D.A_p_m2
    D['g_inj']=g(D.inj_MD_m);D['M']=D.g_c/D.g_inj
    et=float(D.A_p_m2.quantile(2/3));gt=json.loads((c.TAB/'geology_summary.json').read_text())['G_th_m3_per_m2']
    no_screenout=E.t_screenout_s.isna() if 't_screenout_s' in E else np.ones(len(E),dtype=bool)
    D['E_high']=(D.A_p_m2>=et)&no_screenout;D['Gc_high']=D.g_c>=gt
    D['dss_class']=np.select([D.E_high&D.Gc_high,D.E_high&~D.Gc_high,~D.E_high&D.Gc_high],['双甜点','工程甜点','接触地质甜点'],'双非')
    D.to_csv(c.TAB/'independent_matching_134.csv',index=False,encoding='utf-8-sig')
    info={'scope':__doc__,'E_threshold':et,'G_threshold':gt,'counts':D.dss_class.value_counts().to_dict(),
          'g_c_range':[D.g_c.min(),D.g_c.max()],'dual_cases':D[D.dss_class=='双甜点'].case_id.tolist(),
          'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [c.TAB/'eng_134.csv',c.TAB/'eng_layers_134.csv',c.TAB/'geo_profile_used.csv']}}
    (task_env.ROOT/'evidence/independent_matching.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
