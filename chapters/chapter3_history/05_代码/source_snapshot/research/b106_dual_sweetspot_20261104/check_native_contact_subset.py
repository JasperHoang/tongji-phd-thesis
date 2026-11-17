"""Evaluate the complete, predefined 85-case contact subset while other jobs run.

This is not a substitute for the full 134-case analysis. Membership was fixed
from contact geometry, without production outcomes or threshold tuning.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import task_env
task_env.setup()
import dss_common as c
from s4_match_dual import blocked_prediction

ROOT=task_env.ROOT

def main(wait=False):
    E=pd.read_csv(c.TAB/'eng_134.csv');A=pd.read_csv(c.TAB/'eng_layers_134.csv')
    excluded=set(A.loc[((A.K>=133)|(A.K<0))&(A.A_f_m2>0),'case_id'])
    ids=E.loc[~E.case_id.isin(excluded),'case_id'].tolist()
    assert ids==[f'u{i:03d}' for i in range(85)]
    paths=[ROOT/'outputs/jobs'/f'G1_{cid}_actual'/'row.json' for cid in ids]
    while not all(p.is_file() for p in paths):
        if not wait:raise RuntimeError('The predefined 85 actual-production results are not all complete')
        time.sleep(20)
    gp=pd.read_csv(c.TAB/'geo_profile_used.csv');layers=c.layers()
    g=lambda md:np.interp(md,gp.MD_m,gp.g)
    lookup={x.K:float(np.trapezoid(g(np.linspace(x.top_MD_m,x.bot_MD_m,25)),
             np.linspace(x.top_MD_m,x.bot_MD_m,25))/(x.bot_MD_m-x.top_MD_m)) for x in layers.itertuples()}
    A=A[A.case_id.isin(ids)].copy();A['g']=A.K.map(lookup);assert A.g.notna().all()
    terms=['A_near','A_p_far','A_part_far','A_un_far']
    for t in terms:A['P_'+t]=A[t+'_m2']*A.g
    P=A.groupby('case_id')[['P_'+t for t in terms]].sum()
    D=E[E.case_id.isin(ids)][['case_id','u_s_m','inj_MD_m']].merge(P,left_on='case_id',right_index=True)
    N={cid:json.loads(p.read_text('utf-8'))['Np_30d_m3'] for cid,p in zip(ids,paths)}
    D['Np_actual_m3']=D.case_id.map(N)
    y=D.Np_actual_m3.to_numpy();depth=D.u_s_m.to_numpy()
    pred,folds=blocked_prediction(D[['P_'+t for t in terms]].to_numpy(),y,depth)
    D['Np_hat_blocked_subset_m3']=pred
    D.to_csv(ROOT/'evidence/native_contact_85_early.csv',index=False,encoding='utf-8-sig')
    result={'scope':__doc__,'n':85,'blocked_spearman':float(spearmanr(pred,y)[0]),
            'blocked_RMSE_m3':float(np.sqrt(np.mean((pred-y)**2))),
            'actual_mean_m3':float(y.mean()),'actual_min_m3':float(y.min()),'actual_max_m3':float(y.max()),
            'folds':folds,'excluded_cases':sorted(excluded),
            'definition':'No direct fracture-face contact with K>=133 or K<0; 10 m blocks and 5 m buffer.'}
    (ROOT/'evidence/native_contact_85_early.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['folds','excluded_cases']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args();main(args.wait)
