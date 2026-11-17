"""Out-of-sample parameter experiments using the main-batch matching coefficients."""
from pathlib import Path
import json,argparse,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import task_env
task_env.setup()
import dss_common as c
import s1_eng_metrics as eng
from analyze_completed import profile,layer_response,coupled,dump
ROOT=task_env.ROOT;OUT=ROOT/'outputs';TAB=c.TAB
IDS=['u020','u041','u043','u052','u062','u127']
TERMS=['A_near','A_p_far','A_part_far','A_un_far']

def engineering_case(cid,lam,layers):
    name=f'{cid}_lambda{lam:+.1f}';prop=OUT/'contrast/proppant'/name
    summary=json.loads((prop/'summary.json').read_text('utf-8'))['rows'][0]
    oldload=c.load_proppant
    try:
        c.load_proppant=lambda case_id:oldload(case_id,1,prop)
        m,lay=eng.metrics(cid,layers)
    finally:c.load_proppant=oldload
    m.update(lambda_value=lam,t_screenout_s=summary['t_screenout_s'])
    # These three fields originally came from the unchanged one-dimensional layer
    # table, not the transformed two-dimensional stress field. Name that distinction.
    for key in ['inj_sigma_MPa','body_sigma_MPa','body_p_sigma_MPa']:
        if key in m:m['original_layer_'+key]=m.pop(key)
    pl=OUT/'contrast/pl3d'/name
    pv=json.loads((pl/'validation.json').read_text('utf-8'))
    if not pv['passed']:raise ValueError(f'{name}: numerical validation failed')
    history=json.loads((pl/'accepted_pressure.json').read_text('utf-8'));terminal=history[-1]
    if abs(terminal['time_s']-90)>1e-7:raise ValueError(f'{name}: incomplete pressure history')
    m.update(pl3d_mass_error=pv['max_mass_relative_error_recomputed'],
             pressure_flag_terminal=terminal['negative_fluid_cells']>0 or terminal['max_abs_net_MPa']>100,
             pressure_flag_history=any(v['negative_fluid_cells']>0 or v['max_abs_net_MPa']>100 for v in history),
             history_min_fluid_MPa=min(v['min_fluid_MPa'] for v in history),
             history_max_abs_net_MPa=max(v['max_abs_net_MPa'] for v in history),
             terminal_min_fluid_MPa=terminal['min_fluid_MPa'],terminal_max_abs_net_MPa=terminal['max_abs_net_MPa'])
    flagged=[v for v in history if v['negative_fluid_cells']>0 or v['max_abs_net_MPa']>100]
    m.update(pressure_flag_history_steps=len(flagged),accepted_history_steps=len(history),
             first_pressure_flag_time_s=flagged[0]['time_s'] if flagged else np.nan,
             last_pressure_flag_time_s=flagged[-1]['time_s'] if flagged else np.nan)
    P=oldload(cid,1,prop);Z=c.zones(P)
    with np.load(pl/'state_00090.000s.npz') as snap:
        nx,ny=int(snap['nx']),int(snap['ny']);depth=snap['depth_m'].reshape(ny,nx)
        order=np.argsort(depth[:,0]);stress=snap['stress_pa'].reshape(ny,nx)[order]/1e6
        assert np.array_equal(depth[order,0],P['u'])
        active=snap['active'];bad=active&((snap['fluid_pressure_pa']<0)|(np.abs(snap['net_pressure_pa'])>1e8))
        m['terminal_pressure_flag_cells']=int(bad.sum())
        m['terminal_pressure_flag_channel_cells']=int((bad&snap['channel']).sum())
        m['terminal_pressure_flag_partial_tip_cells']=int((bad&(snap['fill_fraction']<1-1e-9)).sum())
        m['terminal_pressure_flag_volume_fraction']=float(snap['aperture_m'][bad].sum()/snap['aperture_m'][active].sum())
    iz=int(np.argmin(abs(P['u']-P['us'])));ix=int(np.argmin(abs(P['x']-P['xs'])))
    m['case_source_sigma_MPa']=float(stress[iz,ix])
    m['case_width_weighted_sigma_MPa']=float(np.average(stress[P['frac']],weights=P['w'][P['frac']]))
    m['case_support_area_mean_sigma_MPa']=float(stress[Z==2].mean()) if (Z==2).any() else np.nan
    if np.isfinite(m['t_screenout_s']):m['propped_class']='支撑不足'
    lay['lambda_value']=lam
    return m,lay

def engineering():
    layers=c.layers();rows=[];lays=[]
    for lam in [1,.5,0,-.5,-1]:
        for cid in IDS:
            m,lay=engineering_case(cid,lam,layers);rows.append(m);lays.append(lay)
    out=pd.DataFrame(rows);out.to_csv(TAB/'eng_contrast_30.csv',index=False,encoding='utf-8-sig')
    pd.concat(lays).to_csv(TAB/'eng_contrast_layers.csv',index=False,encoding='utf-8-sig')
    result={'completed_fracture_and_proppant_cases':30,'production_included':False,
            'pl3d_mass_error_max':float(out.pl3d_mass_error.max()),
            'terminal_pressure_flags':int(out.pressure_flag_terminal.sum()),
            'history_pressure_flags':int(out.pressure_flag_history.sum()),
            'groups':[{'lambda':float(l),'Ap_median_m2':float(g.A_p_m2.median()),
                       'R_GS_p_median':float(g.R_GS_p.median()),'du_p_median_m':float(g.du_p_m.median()),
                       'support_classes':g.propped_class.value_counts().to_dict()} for l,g in out.groupby('lambda_value')]}
    dump(TAB/'eng_contrast_summary.json',result)
    return out[['case_id','lambda_value','A_p_m2','R_GS_p','du_p_m','propped_class','pressure_flag_terminal']]
def geology_potentials(metrics,lay,gp,layers,fit):
    gl=layer_response(gp,layers);lookup=dict(zip(layers.K,gl))
    lay=lay.copy();lay['g_K']=lay.K.map(lookup)
    ext=lay.K<0;lay.loc[ext,'g_K']=np.interp(lay.loc[ext,'g_sample_MD_m'],gp.MD_m,gp.g)
    if not np.isfinite(lay.g_K).all():raise ValueError('Missing layer g')
    for k in ['A_f','A_p',*TERMS]:metrics['P_'+k]=float((lay[k+'_m2']*lay.g_K).sum())
    metrics['g_inj']=float(np.interp(metrics['inj_MD_m'],gp.MD_m,gp.g))
    metrics['g_c']=metrics['P_A_p']/metrics['A_p_m2'] if metrics['A_p_m2']>0 else np.nan
    metrics['M']=metrics['g_c']/metrics['g_inj']
    beta=np.array([fit['beta'][k] for k in ['近井','有效支撑','部分单层','无支撑']])
    metrics['Np_hat_fixed_main_m3']=float(np.array([metrics['P_'+k] for k in TERMS])@beta)
    return metrics
def contrast():
    mainfit=json.loads((TAB/'dual_fit.json').read_text('utf-8'));gp=profile('geo_ref_G1_h2_L30');layers=c.layers()
    extra=[j for j in json.loads((ROOT/'job_manifest.json').read_text('utf-8')) if j['id'].startswith('contrast_extra_geo_')]
    if extra:
        if not all((OUT/'jobs'/j['id']/'row.json').exists() for j in extra):raise ValueError('Contrast reference extension is incomplete')
        gp=pd.concat([gp,profile('geo_ref_G1_contrast_extension',len(extra))]).sort_values('MD_m')
    rows=[];lays=[]
    for lam in [1,.5,0,-.5,-1]:
        batch=f'contrast/production/lambda{lam:+.1f}';coupled(batch,12)
        for cid in IDS:
            m,lay=engineering_case(cid,lam,layers)
            m=geology_potentials(m,lay,gp,layers,mainfit)
            if np.isfinite(m['t_screenout_s']):m['propped_class']='支撑不足'
            for mode in ['actual','infinite']:
                s=json.loads((OUT/batch/f'{cid}_s1_{mode}/summary.json').read_text('utf-8'))
                m['Np_'+mode+'_m3']=s['report']['30d']['Np_sc_m3']
                m['mass_'+mode]=s['checks']['mass_err'];m['boundary_'+mode]=s['checks']['boundary_D_over_dp']
            m['eta_C']=m['Np_actual_m3']/m['Np_infinite_m3']
            m['E_high']=(m['A_p_m2']>=mainfit['E_th_m2']) and not np.isfinite(m['t_screenout_s'])
            m['Gc_high']=m['g_c']>=mainfit['G_th_m3_per_m2'];m['dual']=m['E_high'] and m['Gc_high']
            rows.append(m);lay['lambda_value']=lam;lays.append(lay)
    out=pd.DataFrame(rows);out.to_csv(TAB/'contrast_30.csv',index=False,encoding='utf-8-sig')
    pd.concat(lays).to_csv(TAB/'contrast_layers.csv',index=False,encoding='utf-8-sig')
    result={'n':30,'n_production':60,'fixed_main_coefficients_spearman':float(spearmanr(out.Np_hat_fixed_main_m3,out.Np_actual_m3)[0]),
            'pressure_terminal_flag_count':int(out.pressure_flag_terminal.sum()),
            'pressure_history_flag_count':int(out.pressure_flag_history.sum()),
            'pl3d_mass_error_max':float(out.pl3d_mass_error.max()),
            'all_lambda_vs_control':[]}
    nonbaseline=out[out.lambda_value!=1.]
    result['nonbaseline_n']=len(nonbaseline)
    result['nonbaseline_fixed_spearman']=float(spearmanr(nonbaseline.Np_hat_fixed_main_m3,nonbaseline.Np_actual_m3)[0])
    result['nonbaseline_support_potential_spearman']=float(spearmanr(nonbaseline.P_A_p,nonbaseline.Np_actual_m3)[0])
    nonbottom=nonbaseline[nonbaseline.case_id!='u127']
    result['nonbaseline_nonbottom_n']=len(nonbottom)
    result['nonbaseline_nonbottom_potential_spearman']=float(spearmanr(nonbottom.P_A_p,nonbottom.Np_actual_m3)[0])
    result['nonbaseline_nonbottom_fixed_spearman']=float(spearmanr(nonbottom.Np_hat_fixed_main_m3,nonbottom.Np_actual_m3)[0])
    result['baseline_reused_production_count']=sum(bool(json.loads(p.read_text('utf-8')).get('computation_reused'))
       for p in (OUT/'jobs').glob('contrast_*/row.json'))
    clean=out[~out.pressure_flag_terminal]
    result['terminal_clean_n']=len(clean)
    result['terminal_clean_fixed_spearman']=float(spearmanr(clean.Np_hat_fixed_main_m3,clean.Np_actual_m3)[0]) if len(clean)>2 else None
    for lam,g in out.groupby('lambda_value'):
        result['all_lambda_vs_control'].append({'lambda':lam,'n_dual':int(g.dual.sum()),'median_M':float(g.M.median()),
                 'median_Ap':float(g.A_p_m2.median()),'median_Np':float(g.Np_actual_m3.median())})
    dump(TAB/'contrast_summary.json',result);return out
def scenarios():
    fit=json.loads((TAB/'dual_fit.json').read_text('utf-8'));main=pd.read_csv(TAB/'dual_134.csv')
    engtab=pd.read_csv(TAB/'eng_134.csv');laytab=pd.read_csv(TAB/'eng_layers_134.csv');layers=c.layers()
    rows=[]
    for name in ['G1_S1','G1_S2']:
        gp=profile('geo_ref_'+name);coupled('coupled_'+name,12)
        for cid in IDS:
            m=engtab[engtab.case_id==cid].iloc[0].to_dict();lay=laytab[laytab.case_id==cid]
            m=geology_potentials(m,lay,gp,layers,fit);m['scenario']=name
            for mode in ['actual','infinite']:
                s=json.loads((OUT/f'coupled_{name}'/f'{cid}_s1_{mode}/summary.json').read_text('utf-8'))
                m['Np_'+mode+'_m3']=s['report']['30d']['Np_sc_m3']
            m['eta_C']=m['Np_actual_m3']/m['Np_infinite_m3'];rows.append(m)
    base=main[main.case_id.isin(IDS)].copy();base['scenario']='G1';base['Np_hat_fixed_main_m3']=base.Np_hat_m3
    out=pd.concat([base,pd.DataFrame(rows)],ignore_index=True);out.to_csv(TAB/'scenario_18.csv',index=False,encoding='utf-8-sig')
    stats=[]
    for name,g in out.groupby('scenario'):
        joined=g.set_index('case_id').join(base.set_index('case_id')[['Np_actual_m3']],rsuffix='_base')
        nonbottom=g[g.case_id!='u127']
        stats.append({'scenario':name,'n':len(g),'median_actual_Np':float(g.Np_actual_m3.median()),
                      'rank_vs_G1_spearman':float(spearmanr(joined.Np_actual_m3,joined.Np_actual_m3_base)[0]),
                      'fixed_main_prediction_spearman':float(spearmanr(g.Np_hat_fixed_main_m3,g.Np_actual_m3)[0]),
                      'support_potential_spearman':float(spearmanr(g.A_p_m2*g.g_c,g.Np_actual_m3)[0]),
                      'without_u127_n':len(nonbottom),
                      'without_u127_rank_vs_G1_spearman':float(spearmanr(nonbottom.Np_actual_m3,[base.set_index('case_id').loc[cid,'Np_actual_m3'] for cid in nonbottom.case_id])[0]),
                      'without_u127_support_potential_spearman':float(spearmanr(nonbottom.A_p_m2*nonbottom.g_c,nonbottom.Np_actual_m3)[0]),
                      'without_u127_fixed_prediction_spearman':float(spearmanr(nonbottom.Np_hat_fixed_main_m3,nonbottom.Np_actual_m3)[0]),
                      'median_M':float(g.M.median())})
    dump(TAB/'scenario_summary.json',stats);return out
def cu():
    base=pd.read_csv(TAB/'dual_134.csv').set_index('case_id');rows=[]
    for cu in [1e-4,.001,.03]:
        for cid in IDS:
            batch='batch134_G1' if cu==.001 else f'coupled_G1_Cu{cu:g}'
            s=json.loads((OUT/batch/f'{cid}_s1_actual/summary.json').read_text('utf-8'))
            n=s['report']['30d']['Np_sc_m3']
            rows.append({'Cu0_um2cm':cu,'case_id':cid,'Np30_m3':n,'ratio_vs_main':n/base.loc[cid,'Np_actual_m3']})
    out=pd.DataFrame(rows);out.to_csv(TAB/'Cu0_sensitivity.csv',index=False,encoding='utf-8-sig')
    stat=[]
    for val,g in out.groupby('Cu0_um2cm'):
        stat.append({'Cu0_um2cm':val,'spearman_vs_main':float(spearmanr(g.Np30_m3,[base.loc[k,'Np_actual_m3'] for k in g.case_id])[0]),
                     'min_ratio':float(g.ratio_vs_main.min()),'max_ratio':float(g.ratio_vs_main.max())})
    dump(TAB/'Cu0_summary.json',stat);return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['contrast','scenarios','cu','engineering']);a=ap.parse_args()
    print({'contrast':contrast,'scenarios':scenarios,'cu':cu,'engineering':engineering}[a.stage]().to_string(index=False))
