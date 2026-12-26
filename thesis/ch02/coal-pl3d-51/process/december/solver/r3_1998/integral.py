"""Reconstruct the injected volume analytically, compare raw fields and audit pressure-bound cells."""
from crosscheck import *
def verify_all():
    q=read(A/'qualified.json')
    assert q['passed'] and q['depth_m']==1998
    run=P(q['full_state']['path']).parents[2]
    history=rows(run)
    assert len(history)==q['history_rows'] and q['prefix_rows']==655
    s=read(A/'source/config.json')['injection_schedule']
    assert [v['rate_m3_s'] for v in s]==[.03,.04,.8,12.8,12.8]
    t0,t1,t2,t3=(s[i]['start_time_s'] for i in [0,1,2,3])
    assert t0==q['seed_time_s']
    baseline=q['seed_volume_m3']
    def integral(t):
        return .03*(min(t,t1)-t0)+.04*max(0.,min(t,t2)-t1)+.8*max(0.,min(t,t3)-t2)+12.8*max(0.,t-t3)
    expected_end=t3+(3.6-integral(t3))/12.8
    maximum_err=0.
    maximum_diff=0.
    for row in history:
        t=float(row['time_s'])
        injection=integral(t)
        total=float(row['volume_m3'])+float(row['leakoff_m3'])
        maximum_diff=max(maximum_diff,abs(injection-float(row['pumped_since_seed_m3'])))
        maximum_err=max(maximum_err,abs(injection+baseline-total)/(baseline+injection))
    assert maximum_err<=1.e-6 and maximum_diff<=1.e-10 and abs(injection-3.6)<1.e-10 and abs(expected_end-t)<=1.e-9
    full=decode(P(q['full_state']['path']))
    f=full.Ffront.copy()
    f[:,[1,3]]=1998.-f[:,[1,3]]
    extent=dict(length_m=float(np.ptp(f[:,[0,2]])),height_m=float(np.ptp(f[:,[1,3]])),top_depth_m=float(f[:,[1,3]].min()),bottom_depth_m=float(f[:,[1,3]].max()))
    assert all(abs(v-float(history[-1][k]))<1.e-8 for k,v in extent.items())
    support=[]
    for step in q['steps']:
        p=P(step['raw']); run=p.parents[2]
        fr=decode(p)
        c=next(x for x in diagnostics(run,'accepted_supply_guard/accepted_supply.jsonl') if x['time_s']==fr.time and x['passed'] and x['fluid_pressure_sha256']==hasha(fr.pFluid))
        ids=np.array(c['limited_ids'],int)
        record=dict(time_s=fr.time,ids=ids.tolist(),pressure_pa=fr.pFluid[ids].tolist(),leakoff_m3=fr.LkOff[ids].tolist())
        if ids.size:
            a=next(x for x in diagnostics(run,'pressure_supply/iterations.jsonl') if x['old_time_s']==c['old_time_s'] and x['dt_s']==c['dt_s'] and x.get('accepted_EHL_return') and x['limited_ids']==c['limited_ids'] and x['actual_leakoff_m3']==c['actual_leakoff_m3'])
            assert not a['infeasible_storage_ids'] and not a['pressure_clipped'] and not a['release_ids'] and not a['new_negative_ids']
            assert a['constrained_mass_residual_max_abs_m3']<=a['arithmetic_volume_tolerance_m3']
            record['EHL']=a
        support.append(record)
    result=dict(passed=True,verified_history_rows=len(history),seed_time_s=t0,switches_s=[t1,t2,t3],rates_m3_s=[.03,.04,.8,12.8],
                integrated_added_m3=injection,analytic_target_time_s=expected_end,max_injection_discrepancy_m3=maximum_diff,
                max_relative_error=maximum_err,front_extents=extent,pressure_evidence=support,history_sha256=sha(P(q['history'])),
                local_hashes={n:sha(A/n) for n in ['prepare.py','launch.py','terminal.py','crosscheck.py','integral.py','qualified.json','neighbor_and_mass_check.json']})
    write(A/'independent_integral.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('pressure_evidence','local_hashes')},indent=2))
if __name__=='__main__':verify_all()
