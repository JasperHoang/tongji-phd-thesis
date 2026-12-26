"""Extra check of every local mass row, separate from the archived nine gates."""
from pathlib import Path
from make_branch import A,R,O,BASE,RUN,read,sha,write
from scipy import sparse
import numpy as np,sys
def inspect(path,index):
    m=read(path/'map_result.json')
    snapshot=Path(m['observed_snapshot'])
    meta=read(snapshot);npz=snapshot.with_suffix('.npz')
    assert sha(npz)==meta['npz_sha256'] and meta['phase']=='certificate'
    assert meta['actual_certificate']==m['original_supply_certificate'] and meta['finite_native_return']
    with np.load(npz,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    t=meta['dt_s'];area=meta['area_m2'];order=z['component_order']
    F=(sparse.csc_matrix if meta['F_format']=='csc' else sparse.csr_matrix)((z['F_data'],z['F_indices'],z['F_indptr']),shape=tuple(z['F_shape']))
    pressures=np.r_[z['p'][order],np.zeros(F.shape[1]-len(order))]
    demand=(t*np.asarray(F.dot(pressures)).ravel()+t*z['Q'][order]/area-(z['w'][order]-z['old_w'][order]))*area
    assert np.array_equal(demand,z['required_leakoff_system_order']) and np.array_equal(demand,z['native_demand'])
    err=demand-z['actual_leakoff'][order]
    j=int(abs(err).argmax());k=order[j]
    total_injection=t*float(sum(z['Q']))
    limited=np.isin(order,z['limited_ids']);contact=np.isin(order,z['contact_ids'])
    eps=meta['original_row']['arithmetic_volume_tolerance_m3']
    assert np.max(abs(err[limited]),initial=0)<=eps
    assert np.min(z['p'])>=1. and np.all(z['actual_leakoff']>=0) and np.all(z['actual_leakoff']<=z['Carter_potential']+1.e-13)
    return dict(row=index,snapshot=str(snapshot),snapshot_array_sha256=sha(npz),step_s=t,step_injection_m3=total_injection,maximum_abs_residual_m3=float(abs(err[j])),worst_parent=int(z['parent_ids'][k]),worst_is_injection=bool(z['Q'][k]>0),maximum_as_fraction_of_step_injection=float(abs(err[j])/total_injection),signed_sum_m3=float(np.sum(err)),sum_absolute_m3=float(np.sum(abs(err))),pressure_limited_count=int(sum(limited)),maximum_pressure_limited_residual_m3=float(np.max(abs(err[limited]),initial=0.)),original_arithmetic_tolerance_for_limited_rows_m3=eps,contact_parents=z['parent_ids'][order[contact]].tolist(),contact_pressures_pa=z['p'][order[contact]].tolist(),contact_actual_leakoff_m3=z['actual_leakoff'][order[contact]].tolist(),contact_inflow_m3=z['inflow_volume_system_order'][contact].tolist(),contact_storage_change_m3=z['storage_increment_system_order'][contact].tolist(),contact_residual_m3=err[contact].tolist(),maximum_carter_excess_m3=float(np.max(z['actual_leakoff']-z['Carter_potential'],initial=0.)))
def check_runs(runs):
    results=[inspect(RUN/'step_001/native_outer/map_010',268)]
    for r in runs:
        run=Path(r).resolve();run.relative_to(A);rep=read(run/'report.json')
        for s in rep['steps']:
            if s['committed']:
                assert s['native_outer_complete'] and s['all_original_nine_passed'] and s['independent_cumulative_passed']
                d=run/('step_%03d'%s['step'])/'native_outer'/('map_%03d'%s['actual_extended_maps'])
                results.append(inspect(d,s['step_contract']['source_history_rows']+1))
    result=dict(extra_diagnostic=True,units='m3 per accepted time step',formula='dt*net_inflow+dt*Q-(w_new-w_old)*area-actual_leakoff',scope='All rows of the last recorded native EHL operator. Arithmetic feasibility tolerance is imposed only on pressure-limited rows by the original model. This diagnostic does not alter the original gates.',source_reference=str(O/'code/ssd_v15/pressure_supply.py'),source_sha256=sha(O/'code/ssd_v15/pressure_supply.py'),historical_baseline=results[0],new_accepted=results[1:])
    for row in results:print(row['row'],row['maximum_abs_residual_m3'],row['worst_parent'],row['maximum_as_fraction_of_step_injection'],row['pressure_limited_count'],row['contact_residual_m3'])
    return result
if __name__=='__main__':
    result=check_runs(sys.argv[1:])
    write(A/('supply_rows_%03d.json'%result['new_accepted'][-1]['row']),result)
