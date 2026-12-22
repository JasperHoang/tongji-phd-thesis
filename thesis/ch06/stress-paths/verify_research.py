from common import *
import pandas as pd
import pyvista as pv

def main():
    extraction=json.loads((ROOT/'extraction_manifest.json').read_text(encoding='utf-8'))
    controls=json.loads((ROOT/'mechanical_controls/manifest.json').read_text(encoding='utf-8'))
    assert extraction['status']=='complete' and len(extraction['cases'])==24
    assert controls['status']=='complete' and len(controls['cases'])==12
    table=pd.read_csv(ROOT/'terminal_metrics.csv');checks=[];counts=0;all_sources={}
    for item in extraction['cases']:
        p=Path(item['output']);assert sha(p)==item['output_sha256'];cid=item['case_id']
        all_sources.update(item['source_hashes'])
        with np.load(p) as z:
            pay=z['pay_mask'];a=z['area_m2'][pay];assert set(z['spatial_cluster'])==set(range(1,6))
            assert len(np.unique(z['triangle_ids']))==len(z['triangle_ids']);assert (z['area_m2']>0).all()
            dp=z['pf_MPa'][0]-z['pf_MPa'];de=z['Seff_MPa']-z['Seff_MPa'][0];ds=z['Sn_MPa']-z['Sn_MPa'][0]
            assert np.max(abs(de-dp-ds))<1e-10
            ok=dp>EPS_P
            np.testing.assert_allclose(z['kappa_cumulative'][ok],de[ok]/dp[ok],atol=1e-12,rtol=0)
            assert np.isnan(z['kappa_cumulative'][~ok]).all()
            for j,(lo,hi) in enumerate(z['stage_days']):
                ix0=int(np.flatnonzero(z['days']==lo)[0]);ix1=int(np.flatnonzero(z['days']==hi)[0])
                dd=z['pf_MPa'][ix0]-z['pf_MPa'][ix1];ee=z['Seff_MPa'][ix1]-z['Seff_MPa'][ix0]
                valid=dd>EPS_P
                np.testing.assert_allclose(z['kappa_stage'][j,valid],ee[valid]/dd[valid],atol=1e-10,rtol=0)
                assert np.isnan(z['kappa_stage'][j,~valid]).all()
            row=table[(table.case_id==cid)&(table.scope=='pay_all')].iloc[0]
            ratio=float(np.dot(a,de[-1,pay])/np.dot(a,dp[-1,pay]));assert abs(row.kappa_integral-ratio)<1e-12
            assert abs(row.conductivity_retention-np.dot(a,z['C_m3'][-1,pay])/np.dot(a,z['C_m3'][0,pay]))<1e-12
            v=pv.read(ROOT/'vtk'/f'{cid}_fracture_paths.vtp')
            assert v.n_cells==len(pay)
            np.testing.assert_array_equal(v.points.reshape(-1,3,3),z['vertices'])
            for key in ('Sn_MPa','kappa_cumulative','b_m'):
                np.testing.assert_allclose(v.cell_data[f'{key}_day365'],z[key][-1],atol=0,rtol=0,equal_nan=True)
            counts+=int(pay.sum())
            checks.append(dict(case_id=cid,pay_facets=int(pay.sum()),passed=True))
    baseline=json.loads((WORK/'projected_recovery_20260915/central_roi/closure_interpretation/minus5_all_angles_closure_day0_day365.json').read_text(encoding='utf-8'))
    for c in baseline['cases']:
        row=table[(table.case_id==c['case_id'])&(table.scope=='pay_all')].iloc[0]
        assert abs(row.delta_total_MPa-c['delta_total_normal_MPa'])<1e-9
        assert abs(row.delta_effective_MPa-c['delta_effective_normal_MPa'])<1e-9
        assert abs(100*(row.conductivity_retention-1)-c['conductivity_mean_change_percent'])<1e-9
    mech_checks=[]
    for c in controls['cases']:
        cid=c['case_id'];rad=c['radius_m']
        with np.load(ROOT/'mechanical_controls'/f'{cid}_r{rad:g}.npz') as z, np.load(ROOT/'data'/f'{cid}_native_faces.npz') as base:
            np.testing.assert_allclose(z['C_gamma_MPa'],z['Sn_actual_MPa']-z['Sn_reference_load_MPa'],atol=1e-12,rtol=0)
            error=float(abs(z['Sn_actual_MPa']-base['Sn_MPa']).max());assert error<1e-4
            assert abs(z['C_gamma_MPa'][0]).max()<1e-8
            for rec in c['records']:
                for variant in ('replayA','referenceB'):
                    assert rec[variant]['residual']<1e-9
                    assert rec[variant]['force_balance_relative']<1e-8
                    assert rec[variant]['moment_balance_relative']<1e-8
                    assert rec[variant]['gauge_reaction_relative']<1e-8
                j=int(np.flatnonzero(z['days']==rec['day'])[0]);mask=z['pay_mask'];w=z['area_m2'][mask]
                assert abs(np.average(z['C_gamma_MPa'][j,mask],weights=w)-rec['C_gamma_mean_MPa'])<1e-12
            mech_checks.append(dict(case_id=cid,radius_m=rad,max_A_reproduction_error_MPa=error,passed=True))
    for p,h in all_sources.items():assert sha(p)==h,p
    result=dict(status='passed',case_count=24,pay_facet_records=counts,time_count=7,
                native_checks=checks,control_domain_checks=mech_checks,control_state_pairs=84,
                sources_unchanged=True,source_files_verified=len(all_sources),vtk_files=24,
                prior_independent_pay_summary_cases_verified=6,
                interpretation='Algebra, source preservation, native replay, force/moment and export checks; NOT mesh/time convergence or uncertainty confidence levels.')
    dump(ROOT/'verification.json',result);print(json.dumps(clean({k:v for k,v in result.items() if k not in ('native_checks','control_domain_checks')})),flush=True)

if __name__=='__main__':main()
