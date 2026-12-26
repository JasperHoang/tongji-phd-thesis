"""Verify every guessed pressure-set index was taken from a traceable successful EHL map."""
from terminal import *
from verify import hasha
from crosscheck import diagnostics
import ast

def check_run(run,full=True):
    settings=read(run/'continuation_manifest.json')
    source=read(run/'prefix_certificate.json')['exact_checkpoint_supply_certificate']
    assert source['passed'] and sha(P(settings['checkpoint']))==read(A/'source/resume.json')['parent_sha256']
    original=P(settings['checkpoint'])
    journal=diagnostics(run,'accepted_supply_guard/accepted_supply.jsonl')
    accepted=lines(run/'capture/accepted_full_index.jsonl')
    initial=lines(run/'pressure_initialization.jsonl')
    pressure=diagnostics(run,'pressure_supply/iterations.jsonl')
    pressure_calls={}
    for x in pressure:pressure_calls.setdefault(x['call'],[]).append(x)
    first_time=source['time_s']
    assert first_time==settings['checkpoint_time_s']
    parent=decode(original)
    assert source['width_sha256']==hasha(parent.w) and source['fluid_pressure_sha256']==hasha(parent.pFluid)
    assert source['actual_leakoff_sha256']==hasha(parent.LkOff)
    states={round(first_time,9):source}
    timeline=[]
    for rec in accepted:
        s=rec['full_state']
        assert sha(P(s['path']))==s['sha256'] and s['roundtrip_passed']
        new=decode(P(s['path']))
        assert new.time==rec['time_s'] and new.time>parent.time
        c=next(b for b in journal if b['passed'] and b['time_s']==new.time and b['old_time_s']==parent.time and b['width_sha256']==hasha(new.w) and b['fluid_pressure_sha256']==hasha(new.pFluid) and b['actual_leakoff_sha256']==hasha(new.LkOff))
        ids=np.asarray(c['limited_ids'],int)
        assert np.all(np.isin(ids,new.EltCrack)) and np.all(new.LkOff[ids]>=0.)
        assert np.all(abs(new.pFluid[ids]-1.)<=.01)
        states[round(new.time,9)]=c
        timeline.append(dict(time_s=new.time,dt_s=new.time-parent.time,limited_ids=ids.tolist(),
             min_pressure_pa=float(new.pFluid[new.EltCrack].min()),min_limited_leakoff_m3=float(new.LkOff[ids].min()) if ids.size else None,
             sha256=s['sha256']))
        parent=new
    counts={}
    valid={}
    checks=[]
    for a in initial:
        k=a['call']
        src=a['initial_source']
        ids=a['initial_active_ids']
        old,dt=a['old_time_s'],a['dt_s']
        if not full and old>=timeline[-1]['time_s']:break
        assert a['any_returned_arrays_reused']==False
        state=states[round(old,9)]
        assert [round(old,9),state['width_sha256'],state['fluid_pressure_sha256']]==a['old_key']
        if src=='current_step_certificate':
            assert (old,dt) in valid
            assert set(ids)<=set(valid[(old,dt)]['limited_ids']) and a['prior_certified_maps']>0
        elif src=='exact_previous_accepted_certificate':
            assert a['prior_certified_maps']==0 and set(ids)<=set(state['limited_ids'])
        else:assert src=='empty' and ids==[]
        events=pressure_calls.get(k,[])
        if events:
            assert all(z['old_time_s']==old and z['dt_s']==dt and not z['pressure_clipped'] for z in events)
            if events[0]['iteration']==0:assert ids==events[0]['limited_ids']
            final=events[-1]
            if final.get('accepted_EHL_return'):
                assert not final['infeasible_storage_ids'] and not final['release_ids'] and not final['new_negative_ids']
                assert final['constrained_mass_residual_max_abs_m3']<=final['arithmetic_volume_tolerance_m3']
                valid[(old,dt)]=final
        counts[src]=counts.get(src,0)+1
        checks.append(k)
    assert len(checks)>=2*len(accepted)
    if full:
        assert len(initial)==len(checks)
        assert read(run/'execution.json')['native_reached_target'] and read(A/'qualified.json')['passed']
    result=dict(passed=True,terminal=full,namespace=run.name,pressure_initialization_counts=counts,
                pressure_solves=len(checks),accepted_steps=len(accepted),last_accepted_time_s=timeline[-1]['time_s'],
                original_rate_schedule=read(A/'source/config.json')['injection_schedule'],
                same_pressure_equations=True,initialization_only=True,reused_pressure_or_width_arrays=False,
                sha256={f:sha(A/f) for f in ['warm_checks.py','warm_supply.py','launch_warm.py']},
                pressure_solver_sha256=sha(run/'effective_pressure.py'),accepted=timeline)
    out=A/(run.name+('_warm_final.json' if full else '_warm_prefix.json'))
    temp=out.with_suffix('.tmp')
    write(temp,result);temp.replace(out)
    return result

if __name__=='__main__':
    answer=check_run(A/sys.argv[1],len(sys.argv)==2)
    print({k:answer[k] for k in ('passed','terminal','pressure_initialization_counts','pressure_solves','accepted_steps','last_accepted_time_s')})
