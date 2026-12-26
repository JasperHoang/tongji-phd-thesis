"""Re-evaluate the wetting/contact transition from the actual archived fields and logs."""
from seal import s,W,Path
from collections import Counter
import numpy as np
import json
def record(label):
    run=W/label/'run'
    m=s.read(run/'continuation_manifest.json')
    snap=(W/label/'audit/independent_audit.json')
    audit=s.read(snap)
    assert audit['passed'] and audit['accepted']==1
    rec=audit['records'][0]
    before=s.decode(Path(m['checkpoint']))
    after=s.decode(s.verify_full(rec['full_state'])[0])
    stage=Path(s.read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])
    p=stage/'pressure_supply/iterations.jsonl'
    entry=s.parse_lines(p.read_bytes())[-1]
    trial=s.parse_lines((stage/'implicit_front/iterations.jsonl').read_bytes())[-1]
    ehl=trial['ehl']
    cell=10051
    idx=ehl['alltip'].index(cell)
    tip=np.flatnonzero(after.EltTip==cell)
    assert len(tip)==1 and cell in entry['limited_ids']
    assert entry['accepted_EHL_return'] and not entry['pressure_clipped'] and not entry['infeasible_storage_ids']
    assert entry['constrained_mass_residual_max_abs_m3']<=entry['arithmetic_volume_tolerance_m3']
    assert trial['status']==1 and trial['returned_time_s']==after.time
    assert np.isclose(entry['actual_leakoff_m3'],np.sum(after.LkOff),atol=1.e-16,rtol=0)
    assert (cell in after.closed)==(cell in trial['post_ehl_closed']['closed_from_ehl'])
    a=after.mesh.EltArea
    return dict(label=label,step_s=rec['actual_dt_s'],state=rec['full_state'],audit_file=str(snap),
        cell=cell,xy_m=before.mesh.CenterCoor[cell].tolist(),was_inside=bool(cell in before.EltCrack),
        was_contact=bool(cell in before.closed),became_contact=bool(cell in after.closed),
        average_cell_aperture_m=float(after.w[cell]),storage_change_m3=float(a*(after.w[cell]-before.w[cell])),
        fill_fraction=float(after.FillF[tip[0]]),absolute_pressure_Pa=float(after.pFluid[cell]),leakoff_m3=float(after.LkOff[cell]),
        stagnant_by_existing_solver=bool(ehl['stagnant'][idx]),stagnant_count=int(sum(ehl['stagnant'])),
        all_tip_count=len(ehl['alltip']),actual_minimum_constrained_leakoff_before_roundoff_m3=entry['minimum_constrained_leakoff_m3'],
        constrained_max_local_residual_m3=entry['constrained_mass_residual_max_abs_m3'],
        original_arithmetic_volume_tolerance_m3=entry['arithmetic_volume_tolerance_m3'],
        step_relative_balance=rec['step_mass_relative_error'],cumulative_relative_balance=rec['cumulative_relative_error'],
        R=rec['unrelaxed_R'],numerical_not_calibrated=True,pressure_log=str(p),pressure_log_sha256=s.sha(p))
def main():
    a,b=[record(label) for label in ('wet_entry','wet_fine')]
    assert not a['was_inside'] and not a['became_contact'] and b['became_contact'] and b['was_inside']
    evidence=[]
    for label in ('main','align','direct_dt','wet_transition'):
        r=W/label/'run'
        stage=Path(s.read(r/'patch_evidence/ssd_spool.json')['SSD_stage'])
        trials=s.parse_lines(s.complete_lines(stage/'implicit_front/iterations.jsonl'))
        pres=s.parse_lines(s.complete_lines(stage/'pressure_supply/iterations.jsonl'))
        failures=[x for x in trials if 'Multiple roots on shared edge' in x.get('rejection','')]
        infeasible=[x for x in pres if 10051 in x.get('infeasible_storage_ids',[])]
        evidence.append(dict(label=label,dual_root_trial_count=len(failures),
            example_dual_root=failures[0].get('rejection') if failures else None,
            rejected_supply_trial_count_at_10051=len(infeasible),rejected_step_sizes_s=sorted(set(x['dt_s'] for x in infeasible)),
            directory=str(stage)))
    result=dict(transition=[a,b],rejected_trial_evidence=evidence,
        caveat='The local residual at first wetting is comparable with that newly wet cell’s extremely small stored volume. The original absolute roundoff threshold and all independent checks pass. No assertion of relative local accuracy or grid convergence is made.')
    s.write(W/'wetting_contact_audit.json',result)
    print(json.dumps(result['transition'],ensure_ascii=False,indent=2))
if __name__=='__main__': main()
