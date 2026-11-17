"""Fixed-population reanalysis and direct cumulative exchange accounting; no solver runs."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import nnls

REV=Path(__file__).resolve().parent; BASE=REV.parent
sys.path.insert(0,str(BASE));import task_env;task_env.setup()
import dss_common as c
from s4_match_dual import blocked_prediction,weighted_quantile
TAB=BASE/'outputs/main/tables';OUT=REV/'tables';OUT.mkdir(exist_ok=True)
TERMS=['P_A_near','P_A_p_far','P_A_part_far','P_A_un_far']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
def rho(x,y):return float(spearmanr(x,y).statistic)

def stats(s,name,G):
    s=s.copy();n=len(s);E=float(s.A_p_m2.quantile(2/3))
    s['E_high']=s.A_p_m2.ge(E)&s.t_screenout_s.isna();s['Gc_high']=s.g_c.ge(G)
    s['dss_class']=np.select([s.E_high&s.Gc_high,s.E_high&~s.Gc_high,~s.E_high&s.Gc_high],['双甜点','工程甜点','接触地质甜点'],'双非')
    X=s[TERMS].values;y=s.Np_actual_m3.values
    beta=nnls(X,y)[0];pred,folds=blocked_prediction(X,y,s.u_s_m.values)
    s['Np_hat_m3']=X@beta;s['Np_hat_blocked_m3']=pred
    coef=np.linalg.lstsq(np.c_[np.ones(n),np.log(s.A_p_m2),np.log(s.g_c)],np.log(y),rcond=None)[0]
    crit={'测井静态判据':s.inj_K.map(c.layers().set_index('K').eval('phi_pct * So_log')),
          '注入层供液能力':s.g_inj,'有效支撑面积':s.A_p_m2,'支撑接触产能势':s.P_A_p,
          '四项叠合（分块验证）':s.Np_hat_blocked_m3,'四项叠合（拟合内）':s.Np_hat_m3}
    top=set(s.nlargest(10,'Np_actual_m3').case_id);opt=s.nlargest(10,'Np_actual_m3').Np_actual_m3.mean();rows=[]
    for label,v in crit.items():
        pick=s.loc[v.nlargest(10).index];rows.append({'population':name,'criterion':label,'n':n,'rho':rho(v,y),'top10_hits':len(set(pick.case_id)&top),'selected_mean_Np':float(pick.Np_actual_m3.mean()),'optimal_mean_Np':float(opt),'relative_regret':float(1-pick.Np_actual_m3.mean()/opt),'selected_cases':','.join(pick.case_id)})
    out={'n':n,'E_th':E,'G_th':G,'counts':s.dss_class.value_counts().to_dict(),'dual_cases':s.loc[s.dss_class=='双甜点','case_id'].tolist(),
         'a':float(coef[0]),'b':float(coef[1]),'c':float(coef[2]),'rho_Ap':rho(s.A_p_m2,y),'rho_Pp':rho(s.P_A_p,y),'rho_regression':rho(pred,y),
         'rmse_regression':float(np.sqrt(np.mean((pred-y)**2))),'beta':beta.tolist(),'folds':folds,
         'Ap_min':float(s.A_p_m2.min()),'Ap_max':float(s.A_p_m2.max()),'Ap_median':float(s.A_p_m2.median()),'Ap_ratio':float(s.A_p_m2.max()/s.A_p_m2.min()),
         'gc_min':float(s.g_c.min()),'gc_max':float(s.g_c.max()),'gc_ratio':float(s.g_c.max()/s.g_c.min()),
         'shape_counts':s.propped_class.value_counts().to_dict(),'mean_abs_du_up_down':float(s.loc[s.propped_class.isin(['上偏','下偏']),'du_p_m'].abs().mean()),
         'direct_bottom_contact_n':int(s.case_id.isin(native_excluded).sum()),'pressure_flag_n':int(s.pressure_flag.sum())}
    s.to_csv(OUT/f'matching_{name}.csv',index=False,encoding='utf-8-sig');return out,rows,s

def main():
    global native_excluded
    d=pd.read_csv(TAB/'dual_134.csv');old=json.loads((TAB/'dual_fit.json').read_text('utf-8'))
    assert d.case_id.tolist()==[f'u{i:03d}' for i in range(134)]
    assert (d.iloc[:106].inj_K<=132).all() and (d.iloc[106:].inj_K>=133).all()
    native_excluded=set(old['native_contact_subset']['excluded_cases']);g=old['G_th_m3_per_m2']
    results={};rows=[];populations={}
    for name,sub in [('primary106',d.iloc[:106]),('full134',d),('native85',d[~d.case_id.isin(native_excluded)]),('primary_open_clean102',d.iloc[:106].loc[lambda s:~s.open_channel_pressure_flag])]:
        results[name],rr,populations[name]=stats(sub,name,g);rows+=rr
    pd.DataFrame(rows).to_csv(OUT/'selection_comparison.csv',index=False,encoding='utf-8-sig')
    gl=pd.read_csv(TAB/'geology_layers.csv');observed=gl[gl.K<=132]
    g_observed=weighted_quantile(observed.g_G1.values,observed.h_m.values,2/3)
    s=populations['primary106']
    results['geology_threshold_scope_sensitivity']={'fixed_background_G':g,'observed_K41_132_G':g_observed,'observed_layer_thickness_m':float(observed.h_m.sum()),'all_background_thickness_m':float(gl.h_m.sum()),'primary106_dual_with_observed_G':int((s.E_high&s.g_c.ge(g_observed)).sum()),'rationale':'Primary comparison changes candidate injection population only. Full geological reference threshold is held fixed; excluding imputed layers from the geological quantile is a separately disclosed sensitivity.'}
    results['threshold_attribution']={'bottom_injection_n':28,'full_E_high_n':int(d.E_high.sum()),'bottom_E_high_n':int(d.iloc[106:].E_high.sum()),'E_reduction_m2':old['E_th_m2']-results['primary106']['E_th'],'interpretation':'Population composition changes the Ap quantile. Porosity imputation does not directly enter the engineering Ap calculation; its effect on production is not isolated by filtering injections.'}
    results['quantile_sensitivity']=[]
    for qe in [.5,2/3,.75]:
        et=float(s.A_p_m2.quantile(qe));results['quantile_sensitivity'].append({'q_E':qe,'E_th':et,'G_th_fixed':g,'dual_n':int((s.A_p_m2.ge(et)&s.g_c.ge(g)).sum())})
    # The half-space cumulative exchange array is signed; never clip reverse exchange.
    flow=[];cross=[];checks=[];source=[]
    for cid in d.case_id:
        p=BASE/'outputs/batch134_G1'/f'{cid}_s1_actual';fp=p/'fields.npz'
        meta=json.loads((p/'summary.json').read_text('utf-8'));lay=pd.read_csv(p/'layers.csv')
        pp=BASE/'archive/reproducibility/inputs/proppant_main134/fields'/f'{cid}_s1.npz'
        with np.load(pp,allow_pickle=False) as pz:
            x=pz['x_m'];u=pz['u_m'];xs=float(pz['source_x_m']);us=float(pz['source_u_m']);dA=float((x[1]-x[0])*(u[1]-u[0]))
        with np.load(fp,allow_pickle=False) as z:
            q=z['Qfm_half_m3'].copy();zone=z['zone'].copy();dist=np.hypot(x[z['pl3d_col']]-xs,u[z['pl3d_row']]-us)
        assert q.ndim==1 and len(q)==len(zone) and np.isfinite(q).all() and set(np.unique(zone))<={0,1,2}
        near=dist<=5;total=float(q.sum());Bo=float(meta['config']['fluid']['B_o']);qsc=2*total/Bo
        err=abs(qsc-lay.inflow_sc_m3.sum())/max(abs(qsc),1e-15)
        assert total>0 and err<1e-8,(cid,err)
        base={'case_id':cid,'inj_MD_m':float(d.set_index('case_id').loc[cid,'inj_MD_m']),'net_exchange_half_res_m3':total,'net_exchange_surface_m3':qsc,
              'Np_surface_m3':meta['report']['30d']['Np_sc_m3'],'net_outward_cells_n':int((q<0).sum()),'net_outward_magnitude_fraction':float(-q[q<0].sum()/total),'Q_minus_Np_surface_m3':qsc-meta['report']['30d']['Np_sc_m3']}
        masks={'near':near,'effective':zone==2,'partial':zone==1,'unpropped':zone==0,'effective_far':~near&(zone==2),'partial_far':~near&(zone==1),'unpropped_far':~near&(zone==0)}
        for key,mask in masks.items():
            base[f'{key}_share']=float(q[mask].sum()/total);base[f'{key}_area_m2']=float(mask.sum()*dA)
        for radius in [2,10]:base[f'near{radius}_share']=float(q[dist<=radius].sum()/total)
        assert abs(sum(base[f'{k}_share'] for k in ['near','effective_far','partial_far','unpropped_far'])-1)<1e-12
        for loc,mask in [('近井',near),('远处',~near)]:
            for zid,label in [(2,'有效支撑'),(1,'部分单层'),(0,'无支撑')]:
                m=mask&(zone==zid);cross.append({'case_id':cid,'distance_zone':loc,'support_zone':label,'net_exchange_half_res_m3':float(q[m].sum()),'net_exchange_share':float(q[m].sum()/total),'area_m2':float(m.sum()*dA)})
        flow.append(base);checks.append({'case_id':cid,'vs_layers_relative_error':err});source.append({'case_id':cid,'field_path':str(fp),'field_sha256':sha(fp),'proppant_coordinates_sha256':sha(pp)})
    f=pd.DataFrame(flow);f.to_csv(OUT/'direct_inflow_134.csv',index=False,encoding='utf-8-sig');pd.DataFrame(cross).to_csv(OUT/'direct_inflow_cross_134.csv',index=False,encoding='utf-8-sig')
    shares=[col for col in f if col.endswith('_share')];flow_stats={}
    for name,sub in populations.items():
        ff=f[f.case_id.isin(sub.case_id)];flow_stats[name]={}
        for col in shares:
            a=ff[col];flow_stats[name][col]={'median':float(a.median()),'q25':float(a.quantile(.25)),'q75':float(a.quantile(.75)),'min':float(a.min()),'max':float(a.max()),'pooled_exchange_weighted':float(np.average(a,weights=ff.net_exchange_half_res_m3))}
    flow_stats['u020']=f.set_index('case_id').loc['u020'].to_dict()
    flow_stats['audit']={'cases':134,'max_vs_layers_relative_error':max(x['vs_layers_relative_error'] for x in checks),'max_outward_fraction':float(f.net_outward_magnitude_fraction.max()),'cases_with_net_outward_cells':int((f.net_outward_cells_n>0).sum()),'max_exchange_vs_production_abs_surface_m3':float(f.Q_minus_Np_surface_m3.abs().max()),'sign_convention':'Positive matrix-to-fracture, negative reverse exchange; fractions are signed cumulative NET exchange. Near and support-zone marginals overlap; the four exclusive zones sum to one.'}
    dump('direct_inflow_summary.json',flow_stats);dump('population_results.json',results)
    con=pd.read_csv(TAB/'contrast_30.csv');con['E_high_primary']=con.A_p_m2.ge(results['primary106']['E_th']);con['dual_primary']=con.E_high_primary&con.g_c.ge(g)
    con.to_csv(OUT/'contrast_with_primary_threshold.csv',index=False,encoding='utf-8-sig')
    groups=[]
    for lam,gr in con.groupby('lambda_value',sort=False):groups.append({'lambda':float(lam),'n':len(gr),'dual_n_primary':int(gr.dual_primary.sum()),'M_median':float(gr.M.median()),'Np_median':float(gr.Np_actual_m3.median())})
    dump('contrast_threshold_summary.json',groups)
    (REV/'evidence/reanalysis_sources.json').write_text(json.dumps({'main_table_sha256':sha(TAB/'dual_134.csv'),'original_fit_sha256':sha(TAB/'dual_fit.json'),'fields':source,'all_134_field_partitions_passed':True,'no_solver_reruns':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{kk:v for kk,v in vv.items() if kk in ['n','E_th','G_th','b','c','rho_Ap','rho_Pp','rho_regression','counts','dual_cases','direct_bottom_contact_n']} for k,vv in results.items() if isinstance(vv,dict)},ensure_ascii=False,indent=2))
    print('GEO THRESHOLD',results['geology_threshold_scope_sensitivity']);print('INFLOW',flow_stats['primary106']);print('AUDIT',flow_stats['audit'])
if __name__=='__main__':main()
