from common import *
import time, gc, argparse

def add_path_stats(r,dp,ds,de,w,eps=EPS_P):
    ok=dp>eps;den=weighted(dp,w)
    r.update(pressure_drop_MPa=den,delta_total_MPa=weighted(ds,w),delta_effective_MPa=weighted(de,w),
             eligible_area_fraction=float(w[ok].sum()/w.sum()),excluded_area_fraction=float(w[~ok].sum()/w.sum()),
             kappa_integral=weighted(de,w)/den if den>eps else np.nan,
             gamma_integral=-weighted(ds,w)/den if den>eps else np.nan)
    r['kappa_supported_integral']=float(np.dot(w[ok],de[ok])/np.dot(w[ok],dp[ok])) if ok.any() else np.nan
    kval=de[ok]/dp[ok]
    for key,value in zip(('kappa_q05','kappa_q50','kappa_q95'),quantile(kval,w[ok])):r[key]=float(value)
    r['kappa_gt1_fraction_of_eligible']=float(w[ok][kval>1].sum()/w[ok].sum()) if ok.any() else np.nan
    r['total_loading_area_fraction']=float(w[ds>EPS_S].sum()/w.sum())
    r['effective_loading_area_fraction']=float(w[de>EPS_S].sum()/w.sum())
    r['excluded_delta_total_MPa']=weighted(ds[~ok],w[~ok]) if (~ok).any() else np.nan

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    out=ROOT/'data';out.mkdir(exist_ok=True)
    original=csvread(BATCH/'interfracture_stress_paths_20260912/fracture_closure_summary.csv')
    lookup={(r['case_id'],int(r['day'])):r for r in original if r['scope']=='all_fracture_faces'}
    intersects=csvread(BATCH/'interfracture_stress_paths_20260912/fracture_intersections.csv')
    manifest=dict(status='running',times_days=DAYS,pressure_threshold_MPa=EPS_P,recovery_threshold_MPa=EPS_S,
                  sign='compression positive',cohort='fixed native reservoir facets by centroid z [-40,-20], unfiltered by recovery',
                  statistical_unit='24 deterministic scenarios; facets are spatial support, not independent replicates',cases=[])
    histories=[];stages=[];sensitivities=[];terminals=[];matrix=[]
    selected=cases()
    if args.pilot:selected=[next(c for c in selected if c['case_id']=='ds_p00_a000')]
    for c in selected:
        began=time.perf_counter();cid=c['case_id'];run=Path(c['source_run'])
        settings=json.loads((run/'settings.json').read_text(encoding='utf-8'))
        hashes={}
        def record(p,expected=None):
            h=sha(p)
            if expected:assert h==expected,str(p)
            hashes[str(p)]=h
        record(c['mesh_path'],c['mesh_sha256']);record(run/'settings.json');record(run/'reference.npz')
        for name in ('mesh.py','mesh_tools.py'):
            record(CORE/name,settings['source_sha256'][name])
        m=load_mesh(c['mesh_path'])
        with np.load(run/'reference.npz') as z:ref={k:z[k].copy() for k in z.files}
        fm=settings['config']['global']['fracture_mech'];vc=settings['config']['global']['v6']
        kn=settings['contact']['K_n'];knh=vc['K_n_hydraulic'];af=fm['alpha_f'];bmin=fm['a_min_m'];bmax=fm['a_max_m']
        assert af==1 and fm['psi_deg']==0 and vc['aperture_mode']=='effective_stress'
        pay=(m.tri_centers[:,2]>=-40-1e-9)&(m.tri_centers[:,2]<=-20+1e-9)
        local=sorted((r for r in intersects if r['case_id']==cid),key=lambda r:int(r['spatial_fracture']))
        order_map={int(r['source_fracture_id']):int(r['spatial_fracture']) for r in local}
        order=np.array([order_map[int(i)] for i in m.tri_fracture_id])
        near=np.zeros(m.n_tris,bool)
        for row in local:
            pt=np.array([float(row[k]) for k in ('x_m','y_m','z_m')])
            near|=(m.tri_fracture_id==int(row['source_fracture_id']))&(np.linalg.norm(m.tri_centers-pt,axis=1)<=3)
        fields={k:[] for k in ('Sn_MPa','pf_MPa','Seff_MPa','b_m','C_m3','b_pressure_only_m')}
        checks=dict(aperture_max_error_m=0.,pressure_average_max_error_Pa=0.,stored_C_relative_error=0.,existing_mean_max_error_MPa=0.,algebra_max_error_MPa=0.)
        for day in DAYS:
            pth=statepath(c,int(day));record(pth,c['source_state_sha256'].get(pth.name))
            s=loadstate(c,int(day));pf=s['p_frac']/1e6;sn=native_normal(m,s,ref,kn);se=sn-af*pf
            if day==0:
                se0=se.copy();sn0=sn.copy();pf0=pf.copy()
                np.testing.assert_allclose(s['u'],ref['u_ref'],rtol=0,atol=0)
            pb=.5*(s['p'][m.tri_plus_cell]+s['p'][m.tri_minus_cell])
            err=float(abs(pb-s['p_frac']).max());checks['pressure_average_max_error_Pa']=max(checks['pressure_average_max_error_Pa'],err);assert err<.01
            expected=np.clip(m.tri_aperture-(se-se0)*1e6/knh,bmin,bmax)
            err=float(abs(expected-s['aperture_hydraulic']).max());checks['aperture_max_error_m']=max(checks['aperture_max_error_m'],err);assert err<1e-10
            b=s['aperture_hydraulic'];C=b**3/12
            # Independent saved mD.m output conversion uses exact SI millidarcy.
            saved=s['conductivity_mD_m']*9.869233e-16
            rel=float(np.max(abs(saved-C)/np.maximum(C,1e-30)));checks['stored_C_relative_error']=max(checks['stored_C_relative_error'],rel);assert rel<2e-7
            ponly=np.clip(m.tri_aperture-(pf0-pf)*1e6/knh,bmin,bmax)
            for key,val in zip(fields,(sn,pf,se,b,C,ponly)):fields[key].append(val.copy())
            if (cid,int(day)) in lookup:
                old=lookup[(cid,int(day))]
                for key,values in [('total_normal_MPa',sn),('effective_normal_MPa',se),('pressure_MPa',pf)]:
                    err=abs(weighted(values,m.tri_areas)-float(old[key]));checks['existing_mean_max_error_MPa']=max(checks['existing_mean_max_error_MPa'],err);assert err<1e-8
        fields={k:np.array(v) for k,v in fields.items()}
        dp=fields['pf_MPa'][0]-fields['pf_MPa'];ds=fields['Sn_MPa']-fields['Sn_MPa'][0];de=fields['Seff_MPa']-fields['Seff_MPa'][0]
        checks['algebra_max_error_MPa']=float(abs(de-ds-dp).max());assert checks['algebra_max_error_MPa']<1e-10
        kval=np.divide(de,dp,out=np.full_like(dp,np.nan),where=dp>EPS_P)
        ivals=[(i-1,i) for i in range(1,len(DAYS))]+[(4,6)]
        stage_dp=np.array([fields['pf_MPa'][a]-fields['pf_MPa'][b] for a,b in ivals])
        stage_ds=np.array([fields['Sn_MPa'][b]-fields['Sn_MPa'][a] for a,b in ivals])
        stage_de=stage_ds+stage_dp
        stage_k=np.divide(stage_de,stage_dp,out=np.full_like(stage_dp,np.nan),where=stage_dp>EPS_P)
        recovery=fields['Sn_MPa'][-1]-fields['Sn_MPa'].min(0);decline=fields['Sn_MPa'][0]-fields['Sn_MPa'].min(0)
        recovered=(recovery>EPS_S)&(decline>EPS_S)
        groups=[('pay_all',0,pay),('whole_all',0,np.ones(m.n_tris,bool)),('pay_near_well_3m',0,pay&near)]
        groups += [('pay_cluster',g,pay&(order==g)) for g in range(1,6)]
        base=dict(case_id=cid,contrast_MPa=c['contrast_MPa'],angle_deg=c['angle_deg'])
        for scope,g,mask in groups:
            assert mask.any();w=m.tri_areas[mask];area=w.sum()
            c0=weighted(fields['C_m3'][0,mask],w)
            for j,day in enumerate(DAYS):
                row=dict(**base,scope=scope,cluster=g,day=int(day),faces=int(mask.sum()),area_m2=float(area))
                for key in ('Sn_MPa','pf_MPa','Seff_MPa','b_m','C_m3'):
                    v=fields[key][j,mask];row[key+'_mean']=weighted(v,w)
                    for suff,value in zip(('q05','q50','q95'),quantile(v,w)):row[key+'_'+suff]=float(value)
                row['floor_area_fraction']=float(w[fields['b_m'][j,mask]<=bmin+1e-12].sum()/area)
                row['conductivity_retention']=row['C_m3_mean']/c0
                row['pressure_only_b_mean_m']=weighted(fields['b_pressure_only_m'][j,mask],w)
                row['pressure_only_C_mean_m3']=weighted(fields['b_pressure_only_m'][j,mask]**3/12,w)
                row['pressure_only_C_retention']=row['pressure_only_C_mean_m3']/c0
                row['mechanical_C_change_normalized_C0']=row['conductivity_retention']-row['pressure_only_C_retention']
                add_path_stats(row,dp[j,mask],ds[j,mask],de[j,mask],w)
                histories.append(row)
                if day==365:
                    term=dict(row);term.update(recovery_area_fraction=float(w[recovered[mask]].sum()/area),
                        recovered_below_initial_area_fraction=float(w[recovered[mask]&(ds[-1,mask]<-EPS_S)].sum()/area),
                        normal_recovery_mean_all_MPa=weighted(recovery[mask],w),
                        normal_recovery_mean_candidates_MPa=weighted(recovery[mask][recovered[mask]],w[recovered[mask]]) if recovered[mask].any() else np.nan,
                        normal_recovery_q95_MPa=float(quantile(recovery[mask],w,(.95,))[0]))
                    terminals.append(term)
            for j,(a,b) in enumerate(ivals):
                row=dict(**base,scope=scope,cluster=g,start_day=int(DAYS[a]),end_day=int(DAYS[b]),area_m2=float(area))
                add_path_stats(row,stage_dp[j,mask],stage_ds[j,mask],stage_de[j,mask],w)
                stages.append(row)
                if scope in ('pay_all','pay_cluster'):
                    for eps in (.01,.05,.1):
                        r=dict(**base,scope=scope,cluster=g,start_day=int(DAYS[a]),end_day=int(DAYS[b]),pressure_threshold_MPa=eps)
                        add_path_stats(r,stage_dp[j,mask],stage_ds[j,mask],stage_de[j,mask],w,eps);sensitivities.append(r)
        output=out/f'{cid}_native_faces.npz'
        np.savez_compressed(output,days=DAYS,triangle_ids=np.arange(m.n_tris),xyz=m.tri_centers,area_m2=m.tri_areas,normals=m.tri_normals,
            vertices=m.nodes_orig[m.tri_to_nodes],source_cluster=m.tri_fracture_id,spatial_cluster=order,pay_mask=pay,near_well_3m=near,
            b_input_m=m.tri_aperture,kappa_cumulative=kval,stage_days=np.array([(DAYS[a],DAYS[b]) for a,b in ivals]),
            stage_pressure_drop_MPa=stage_dp,stage_delta_total_MPa=stage_ds,kappa_stage=stage_k,
            recovery_Sn_MPa=recovery,decline_Sn_MPa=decline,recovery_candidate=recovered,min_day_Sn=DAYS[fields['Sn_MPa'].argmin(0)],**fields)
        result=dict(**base,source_run=run,mesh_path=c['mesh_path'],source_hashes=hashes,checks=checks,output=output,
                    output_sha256=sha(output),pay_faces=int(pay.sum()),pay_area_m2=float(m.tri_areas[pay].sum()),whole_faces=m.n_tris,
                    elapsed_seconds=time.perf_counter()-began)
        manifest['cases'].append(result);dump(out/f'{cid}_verification.json',result);dump(ROOT/'extraction_manifest.json',manifest)
        print(json.dumps(clean(dict(case=cid,seconds=round(result['elapsed_seconds'],2),pay_faces=int(pay.sum()),aperture_error=checks['aperture_max_error_m']))),flush=True)
        gc.collect()
    for name,rows in [('case_cluster_history.csv',histories),('interval_paths.csv',stages),('pressure_threshold_sensitivity.csv',sensitivities),('terminal_metrics.csv',terminals)]:csvwrite(ROOT/name,rows)
    for item in manifest['cases']:
        for p,h in item['source_hashes'].items():assert sha(p)==h
    manifest.update(status='pilot_complete' if args.pilot else 'complete',original_files_unchanged=True,rows=dict(history=len(histories),stage=len(stages),terminal=len(terminals)))
    dump(ROOT/'extraction_manifest.json',manifest)
    print('COMPLETE',len(selected),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(ROOT/'extraction_failure.json',dict(error=repr(e)));raise
