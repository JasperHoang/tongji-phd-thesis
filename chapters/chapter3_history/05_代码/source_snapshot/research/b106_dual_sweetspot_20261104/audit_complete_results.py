"""Final numerical and source audit, deliberately gated on complete calculations."""
from pathlib import Path
import json,hashlib,collections
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs';PROJECT=ROOT.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8'))

def main():
    jobs=read(ROOT/'job_manifest.json');missing=[j['id'] for j in jobs if not (OUT/'jobs'/j['id']/'row.json').exists()]
    if missing:raise RuntimeError(f'{len(missing)} jobs not complete')
    assert len({j['id'] for j in jobs})==len(jobs)
    row=[];source_codes={};source_tables={};quality=[]
    for j in jobs:
        d=OUT/'jobs'/j['id'];r=read(d/'row.json');inp=read(d/'inputs.json')
        assert r['status']=='ok' and r['job_id']==j['id']
        assert inp['table_sha256']==sha(ROOT/j['table'])
        source_tables[j['table']]=inp['table_sha256']
        for name,digest in inp['solver_sha256'].items():
            assert sha(PROJECT/'research/b106_productivity_20261027'/name)==digest
            source_codes[name]=digest
        if j['kind']=='coupled':
            dest=OUT/j['batch']/r['run'];s=read(dest/'summary.json')
            assert s['inputs']['layer_table_sha256']==inp['table_sha256']
            assert s['config']['mode']==j['mode']
            assert np.isfinite(s['report']['30d']['Np_sc_m3']) and s['report']['30d']['Np_sc_m3']>0
            assert abs(s['report']['30d']['Np_sc_m3']-r['Np_30d_m3'])<1e-10*max(1,r['Np_30d_m3'])
            with np.load(dest/'fields.npz') as z:
                assert all(np.isfinite(z[k]).all() for k in z.files if np.issubdtype(z[k].dtype,np.number))
            if j.get('registry'):
                reg=read(ROOT/j['registry'])['cases'][0]['current_analysis']
                assert reg['source_snapshot_sha256']==sha(reg['source_snapshot'])
                ph=sha(ROOT/j['proppant_dir']/'fields'/f"{j['case']}_s1.npz")
                if inp.get('execution_type')=='verified_identical_input_reuse':
                    proof=read(dest/'reuse_provenance.json')
                    assert all(proof['physical_input_exact_equality'].values())
                    assert proof['requested_job']==j
                    assert proof['requested_snapshot_sha256']==reg['source_snapshot_sha256']
                    assert proof['requested_proppant_sha256']==ph
                    assert s['inputs']['snapshot_sha256']==proof['source_snapshot_sha256']
                    assert s['inputs']['proppant_sha256']==proof['source_proppant_sha256']
                    for name,digest in proof['copied_file_sha256'].items():assert sha(dest/name)==digest
                else:
                    assert s['inputs']['snapshot_sha256']==reg['source_snapshot_sha256']
                    assert s['inputs']['proppant_sha256']==ph
            qc=s['checks']
        else:
            assert np.isfinite(r['NG_end_m3']) and r['NG_end_m3']>0
            assert abs(r['g_end_m3_per_m2']*r['A_ref_m2']-r['NG_end_m3'])<1e-10
            s=read(OUT/j['batch']/'layers'/f"u{j['u']:+06.1f}_summary.json")
            qc={**s['checks'],'mass_err':s['mass_err'],'fm_err':s['fm_err'],'max_lin_residual':s['max_lin_residual']}
        quality.append({'job':j['id'],'mass_err':qc['mass_err'],'fm_err':qc['fm_err'],
                        'max_lin_residual':qc['max_lin_residual'],'boundary_ratio':qc['boundary_D_over_dp'],
                        'conservation_pass':max(qc['mass_err'],qc['fm_err'])<=1e-6,
                        'linear_residual_pass':qc['max_lin_residual']<=1e-8,
                        'boundary_warning':qc['boundary_D_over_dp']>.05})
        row.append(r)
    quality_df=pd.DataFrame(quality)
    quality_df.to_csv(ROOT/'evidence/final_numerical_quality.csv',index=False,encoding='utf-8-sig')
    assert quality_df.conservation_pass.all() and quality_df.linear_residual_pass.all(), 'See final_numerical_quality.csv for numerical failures'
    pressure=read(ROOT/'evidence/main134_pressure_locations.json')
    fit=read(OUT/'main/tables/dual_fit.json')
    assert pressure['historical_flags_reproduced'] and pressure['cases']==134
    assert fit['unflagged_subset']['n']==85 and fit['open_channel_clean_subset']['n']==130
    assert fit['native_contact_subset']['n']==85
    native_early=pd.read_csv(ROOT/'evidence/native_contact_85_early.csv').set_index('case_id').sort_index()
    native_final=pd.read_csv(OUT/'main/tables/native_contact_validation.csv').set_index('case_id').sort_index()
    for col in ['Np_actual_m3','Np_hat_blocked_subset_m3']:
        assert np.allclose(native_early[col],native_final[col],rtol=1e-10,atol=1e-9),col
    assert set(fit['native_contact_subset']['excluded_cases'])=={f'u{i:03d}' for i in range(85,134)}
    assert set(fit['open_channel_clean_subset']['excluded_cases'])==set(pressure['cases_with_flagged_open_channels'])
    independent=pd.read_csv(OUT/'main/tables/independent_matching_134.csv').set_index('case_id').sort_index()
    final_match=pd.read_csv(OUT/'main/tables/dual_134.csv').set_index('case_id').sort_index()
    for col in ['A_p_m2','g_c','g_inj','M']:
        assert np.allclose(independent[col],final_match[col],rtol=1e-12,atol=1e-12),col
    assert independent.dss_class.equals(final_match.dss_class), 'Independent engineering-geology labels changed'
    independent_contrast=pd.read_csv(OUT/'main/tables/independent_contrast_matching_30.csv').set_index(['case_id','lambda_value']).sort_index()
    final_contrast=pd.read_csv(OUT/'main/tables/contrast_30.csv').set_index(['case_id','lambda_value']).sort_index()
    for col in ['A_p_m2','g_c','g_inj','M']:
        assert np.allclose(independent_contrast[col],final_contrast[col],rtol=1e-12,atol=1e-12),col
    assert np.array_equal(independent_contrast.dss_class.eq('双甜点'),final_contrast.dual)
    for r in read(ROOT/'archive/manifest.json'):
        assert sha(r['archive'])==r['sha256']
    registry={c['case_id']:c for c in read(PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json')['cases']}
    for rec in read(ROOT/'evidence/input_fingerprints_134.json'):
        cid=rec['case']
        assert sha(registry[cid]['current_analysis']['source_snapshot'])==rec['snapshot_sha256']
        assert sha(PROJECT/'research/b106_proppant_transport_20261026/outputs/batch134/fields'/f'{cid}_s1.npz')==rec['proppant_sha256']
    comparison=list((OUT/'contrast/verification').glob('*_lambda1_comparison.json'))
    assert len(comparison)==6
    validations=list((OUT/'contrast/pl3d').glob('*/validation.json'))
    assert len(validations)==30 and all(read(v)['passed'] for v in validations)
    assert len(list((OUT/'contrast/proppant').glob('*/summary.json')))==30
    stress_scaling=[]
    for cid in ['u020','u041','u043','u052','u062','u127']:
        def stress(lam):
            with np.load(OUT/'contrast/pl3d'/f'{cid}_lambda{lam:+.1f}'/'state_00090.000s.npz') as z:
                return z['stress_pa'].copy(),z['x_m'].copy(),z['depth_m'].copy()
        s0,x0,u0=stress(0);s1,x1,u1=stress(1)
        assert np.array_equal(x0,x1) and np.array_equal(u0,u1)
        for lam in [-1,-.5,0,.5,1]:
            sl,xl,ul=stress(lam);assert np.array_equal(xl,x0) and np.array_equal(ul,u0)
            delta=float(np.max(np.abs(sl-(s0+lam*(s1-s0)))))
            assert delta<1e-6,(cid,lam,delta)
            stress_scaling.append({'case':cid,'lambda':lam,'affine_scaling_error_Pa':delta})
    (ROOT/'evidence/contrast_stress_scaling_audit.json').write_text(json.dumps(stress_scaling,indent=2),encoding='utf-8')
    result={'all_complete':True,'jobs':len(jobs),'batches':dict(collections.Counter(j['batch'] for j in jobs)),
            'identical_baseline_reused_results':sum(bool(r.get('computation_reused')) for r in row),
            'source_solver_unchanged':source_codes,'layer_tables':source_tables,
            'original_134_snapshots_and_proppant_unchanged':True,'original_5_uploads_unchanged':True,
            'contrast_lambda1_exact_replications':sum(all(v.get('exact',False) for v in read(c)['arrays'].values()) for c in comparison),
            'contrast_validated_90s':30,'contrast_proppant_count':30,
            'contrast_stress_scaling_verified':True,
            'mass_error_max':max(r['mass_err'] for r in row),
            'numerical_thresholds_passed':True,
            'thresholds':{'mass_and_exchange':1e-6,'linear_residual':1e-8,'boundary_warning':.05},
            'boundary_warning_count':int(quality_df.boundary_warning.sum()),
            'boundary_ratio_max':max(r['boundary_D_over_dp'] for r in row),
            'scope':'Numerical completeness, field finiteness, input identity and conservation; not field calibration or independent physical validation.'}
    (ROOT/'evidence/final_calculation_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['batches','source_solver_unchanged','layer_tables']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
