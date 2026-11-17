"""Overlap of completed stress-scaling geometries with G1 geology, before production fitting."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import task_env
task_env.setup()
import dss_common as c

ROOT=task_env.ROOT

def main():
    sources=[c.TAB/'eng_contrast_30.csv',c.TAB/'eng_contrast_layers.csv',
             c.TAB/'geo_profile_used.csv',ROOT/'evidence/independent_matching.json']
    E=pd.read_csv(sources[0]);A=pd.read_csv(sources[1]);gp=pd.read_csv(sources[2]);layers=c.layers()
    fixed=json.loads(sources[3].read_text('utf-8'))
    assert len(E)==30 and len(gp)==158 and not E.duplicated(['case_id','lambda_value']).any()
    g=lambda md:np.interp(md,gp.MD_m,gp.g)
    gk={x.K:float(np.trapezoid(g(np.linspace(x.top_MD_m,x.bot_MD_m,25)),
          np.linspace(x.top_MD_m,x.bot_MD_m,25))/(x.bot_MD_m-x.top_MD_m)) for x in layers.itertuples()}
    A['g']=A.K.map(gk);ext=A.K<0;A.loc[ext,'g']=g(A.loc[ext,'g_sample_MD_m'])
    assert A.g.notna().all()
    A['P_p']=A.A_p_m2*A.g
    P=A.groupby(['case_id','lambda_value'],as_index=False).P_p.sum()
    D=E[['case_id','lambda_value','inj_MD_m','A_p_m2','t_screenout_s','pressure_flag_terminal']].merge(
        P,on=['case_id','lambda_value'],validate='one_to_one')
    D['g_c']=D.P_p/D.A_p_m2;D['g_inj']=g(D.inj_MD_m);D['M']=D.g_c/D.g_inj
    et,gt=fixed['E_threshold'],fixed['G_threshold']
    D['E_high']=(D.A_p_m2>=et)&D.t_screenout_s.isna();D['Gc_high']=D.g_c>=gt
    D['dss_class']=np.select([D.E_high&D.Gc_high,D.E_high&~D.Gc_high,~D.E_high&D.Gc_high],
                            ['双甜点','工程甜点','接触地质甜点'],'双非')
    D.to_csv(c.TAB/'independent_contrast_matching_30.csv',index=False,encoding='utf-8-sig')
    groups=[]
    for lam,v in D.groupby('lambda_value',sort=False):
        groups.append({'lambda':float(lam),'n':len(v),'counts':v.dss_class.value_counts().to_dict(),
                       'dual_cases':v.loc[v.dss_class=='双甜点','case_id'].tolist(),
                       'median_g_c':float(v.g_c.median()),'median_M':float(v.M.median())})
    result={'scope':__doc__,'production_outcomes_used':False,'E_threshold':et,'G_threshold':gt,
            'groups':groups,'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (ROOT/'evidence/independent_contrast_matching.json').write_text(
        json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
