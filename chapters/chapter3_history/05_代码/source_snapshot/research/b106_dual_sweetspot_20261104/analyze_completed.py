"""Source-derived chapter evidence. Every analysis stage checks complete inputs."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import task_env
task_env.setup()
import dss_common as c
from s4_match_dual import weighted_quantile
ROOT=task_env.ROOT;OUT=ROOT/'outputs';TAB=c.TAB
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
def profile(name,expected=158):
    p=OUT/name/'geo_profile.csv';df=pd.read_csv(p)
    if len(df)!=expected or not (df.status=='ok').all() or df.MD_m.duplicated().any():
        raise ValueError(f'{name}: {len(df)}/{expected} complete unique rows required')
    assert np.isfinite(df.g_end_m3_per_m2).all() and (df.g_end_m3_per_m2>0).all()
    return df.sort_values('MD_m').rename(columns={'g_end_m3_per_m2':'g'})
def layer_response(gp,layers):
    return np.array([np.trapezoid(np.interp(np.linspace(r.top_MD_m,r.bot_MD_m,25),gp.MD_m,gp.g),
              np.linspace(r.top_MD_m,r.bot_MD_m,25))/(r.bot_MD_m-r.top_MD_m) for r in layers.itertuples()])
def geology():
    gp=profile('geo_ref_G1_h2_L30');df=c.layers();sub=df[df.K>=41].copy()
    sub['g_G1']=layer_response(gp,sub);sub['h_m']=sub.bot_MD_m-sub.top_MD_m
    th=weighted_quantile(sub.g_G1.to_numpy(),sub.h_m.to_numpy(),2/3)
    sub['G1_high']=sub.g_G1>=th;static=sub.ss_class.isin(c.GS_CLASSES)
    s={'n':len(gp),'G_th_m3_per_m2':th,'layer_g_min':float(sub.g_G1.min()),'layer_g_max':float(sub.g_G1.max()),
       'layer_g_max_min_ratio':float(sub.g_G1.max()/sub.g_G1.min()),
       'thickness_total_m':float(sub.h_m.sum()),'G1_high_thickness_m':float(sub.loc[sub.G1_high,'h_m'].sum()),
       'static_GS_thickness_m':float(sub.loc[static,'h_m'].sum()),
       'static_GS_in_G1_high_thickness_fraction':float(sub.loc[static&sub.G1_high,'h_m'].sum()/sub.loc[static,'h_m'].sum()),
       'static_dynamic_agreement_thickness_fraction':float(sub.loc[static==sub.G1_high,'h_m'].sum()/sub.h_m.sum()),
       'g_mass_error_max':float(gp.mass_err.max()),'g_boundary_ratio_max':float(gp.boundary_D_over_dp.max()),
       'g_beyond_inflow_max':float(gp.inflow_share_beyond_table.max()),
       'interpretation':'Each-version quantile selects relative high layers; resulting thickness is constrained by definition, not absolute resource gain.'}
    for label in ['Ⅰ','Ⅱ','Ⅲ','Ⅳ']:
        k=sub.ss_class==label
        s[f'class_{label}_high_fraction']=float(sub.loc[k&sub.G1_high,'h_m'].sum()/sub.loc[k,'h_m'].sum()) if k.any() else None
    p0=OUT/'geo_ref_G0_h2_L30/geo_profile.csv'
    if p0.exists() and len(pd.read_csv(p0))==158:
        g0=profile('geo_ref_G0_h2_L30');g0.to_csv(TAB/'geo_profile_G0.csv',index=False,encoding='utf-8-sig')
        sub['g_G0']=layer_response(g0,sub);th0=weighted_quantile(sub.g_G0.to_numpy(),sub.h_m.to_numpy(),2/3)
        h0=sub.g_G0>=th0;h1=sub.G1_high
        s.update(G0_threshold=th0,G0_high_thickness_m=float(sub.loc[h0,'h_m'].sum()),
                 G0_G1_high_weighted_Jaccard=float(sub.loc[h0&h1,'h_m'].sum()/sub.loc[h0|h1,'h_m'].sum()),
                 G1_G0_median_g_ratio=float((sub.g_G1/sub.g_G0).median()),
                 G0_G1_spearman=float(spearmanr(sub.g_G1,sub.g_G0)[0]),
                 G0_above_fixed_G1_threshold_m=float(sub.loc[sub.g_G0>=th,'h_m'].sum()),
                 G1_above_fixed_G1_threshold_m=float(sub.loc[h1,'h_m'].sum()))
    gp.to_csv(TAB/'geo_profile_used.csv',index=False,encoding='utf-8-sig')
    sub.to_csv(TAB/'geology_layers.csv',index=False,encoding='utf-8-sig')
    dump(TAB/'geology_summary.json',s);return s
def geo_sensitivity():
    main=profile('geo_ref_G1_h2_L30');sub=c.layers().query('K>=41').copy();w=(sub.bot_MD_m-sub.top_MD_m).to_numpy()
    names=['G1_h1_L30','G1_h4_L30','G1_h2_L60','G1_kv0.01','G1_kv0.2',
           'G1_Sor0.1_n2','G1_Sor0.2_n2','G1_Sor0.15_n1.5','G1_Sor0.15_n3']
    rows=[]
    for name in names:
        gp=profile('geo_ref_'+name,40);ref=gp[['MD_m']].copy();ref['g']=np.interp(ref.MD_m,main.MD_m,main.g)
        a,b=layer_response(gp,sub),layer_response(ref,sub)
        th=weighted_quantile(a,w,2/3);thb=weighted_quantile(b,w,2/3)
        hi,hb=a>=th,b>=thb
        ids=gp.MD_m.between(sub.top_MD_m.min(),sub.bot_MD_m.max())
        rows.append({'scenario':name,'sample_n':len(gp),'long7_sample_n':int(ids.sum()),
          'spearman_g_at_same_depths':float(spearmanr(gp.loc[ids,'g'],ref.loc[ids,'g'])[0]),
          'median_response_ratio':float(np.median(a/b)),'high_thickness_m':float(w[hi].sum()),
          'reference_high_thickness_m':float(w[hb].sum()),'high_weighted_Jaccard':float(w[hi&hb].sum()/w[hi|hb].sum()),
          'threshold':th,'mass_err_max':float(gp.mass_err.max()),'boundary_ratio_max':float(gp.boundary_D_over_dp.max())})
    out=pd.DataFrame(rows);out.to_csv(TAB/'geology_sensitivity.csv',index=False,encoding='utf-8-sig');return out
def coupled(batch,expected):
    d=pd.read_csv(OUT/batch/'runs_summary.csv')
    if len(d)!=expected or d.run.duplicated().any():raise ValueError(f'{batch}: {len(d)}/{expected}')
    return d
def production_audit():
    sys.path.insert(0,str(ROOT.parent/'b106_productivity_20261027'))
    import case_input
    coupled('batch134_G1',268)
    records=[];near_records=[];zone_records=[];static_records=[]
    ids=[f'u{i:03d}' for i in range(134)]
    ss=c.layers().set_index('K').ss_class.to_dict()
    for cid in ids:
        for mode in ['actual','infinite']:
            p=OUT/'batch134_G1'/f'{cid}_s1_{mode}'
            s=json.loads((p/'summary.json').read_text('utf-8'));checks=s['checks']
            record={'case_id':cid,'mode':mode,'Np30_m3':s['report']['30d']['Np_sc_m3'],
                    'q30_m3d':s['report']['30d']['q_sc_m3d'],'runtime_s':s['runtime_s'],**checks}
            records.append(record)
            layers=pd.read_csv(p/'layers.csv');gs=layers.K.map(ss).isin(c.GS_CLASSES)
            static_records.append({'case_id':cid,'mode':mode,
                 'static_GS_inflow_fraction':float(layers.loc[gs,'inflow_sc_m3'].sum()/layers.inflow_sc_m3.sum()),
                 'static_GS_contact_fraction':float(layers.loc[gs,'contact_m2'].sum()/layers.contact_m2.sum())})
            if cid in ['u020','u041','u043','u052','u062','u127']:
                with np.load(p/'fields.npz') as f:
                    # Map each fracture-cell center back to the original PL3D grid.
                    case=case_input.load_case(cid,1,ROOT.parent/'b106_proppant_transport_20261026/outputs/batch134')
                    names=f.files
                    # Schema-specific indexing is deliberately validated, never guessed.
                    if all(k in names for k in ['pl3d_row','pl3d_col','Qfm_half_m3']):
                        distance=np.hypot(case.x[f['pl3d_col']]-case.source_x,case.u[f['pl3d_row']]-case.source_u)
                        q=f['Qfm_half_m3'];tot=q.sum()
                        for radius in [2,5,10]:near_records.append({'case_id':cid,'mode':mode,'radius_m':radius,'inflow_fraction':float(q[distance<=radius].sum()/tot)})
                        for zid,label in [(0,'无支撑'),(1,'部分单层'),(2,'有效支撑')]:
                            zone_records.append({'case_id':cid,'mode':mode,'zone':label,
                                                 'inflow_fraction':float(q[f['zone']==zid].sum()/tot)})
                    else:raise KeyError('Missing fracture-cell mapping for inflow audit')
    a=pd.DataFrame(records);a.to_csv(TAB/'production_numeric_audit.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(static_records).to_csv(TAB/'production_static_contact.csv',index=False,encoding='utf-8-sig')
    if near_records:pd.DataFrame(near_records).to_csv(TAB/'production_near_inflow.csv',index=False,encoding='utf-8-sig')
    if zone_records:pd.DataFrame(zone_records).to_csv(TAB/'production_zone_inflow.csv',index=False,encoding='utf-8-sig')
    finite=a[a['mode']=='actual'];inf=a[a['mode']=='infinite'];ratio=finite.set_index('case_id').Np30_m3/inf.set_index('case_id').Np30_m3
    result={'n_actual':len(finite),'n_infinite':len(inf),'Np_actual_min':float(finite.Np30_m3.min()),'Np_actual_max':float(finite.Np30_m3.max()),
       'Np_actual_median':float(finite.Np30_m3.median()),'Np_infinite_min':float(inf.Np30_m3.min()),'Np_infinite_max':float(inf.Np30_m3.max()),
       'eta_min':float(ratio.min()),'eta_max':float(ratio.max()),'eta_median':float(ratio.median()),
       'mass_max':float(a.mass_err.max()),'fm_max':float(a.fm_err.max()),'linear_residual_max':float(a.max_lin_residual.max()),
       'boundary_ratio_max':float(a.boundary_D_over_dp.max()),'beyond_inflow_max':float(a.inflow_share_beyond_table.max()),
       'best_actual':finite.nlargest(10,'Np30_m3')[['case_id','Np30_m3']].to_dict('records')}
    dump(TAB/'production_summary.json',result);return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['geology','geo-sensitivity','production']);args=ap.parse_args()
    c.ensure_out();r={'geology':geology,'geo-sensitivity':geo_sensitivity,'production':production_audit}[args.stage]()
    print(r.to_string(index=False) if isinstance(r,pd.DataFrame) else json.dumps(r,ensure_ascii=False,indent=2))
