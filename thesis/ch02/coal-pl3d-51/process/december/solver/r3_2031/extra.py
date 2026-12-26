"""Observe the original nonlinear supply and front trials, with no state edits."""
import numpy as np,json
def install(ctx,mode):
    root=ctx['output']
    coupling=ctx['coupling']
    # Audit complementarity rows in Pa and m3, without writing any system arrays.
    import sys
    supply=ctx['patch'].supply
    original_rec=supply.record
    def spy_record(row):
        f=sys._getframe(1)
        while f and not ('system_args' in f.f_locals and 'required' in f.f_locals):f=f.f_back
        if f and len(row.get('limited_ids',[])):
            g=f.f_locals
            ids=np.array(g['system_args'][0])[g['local']]
            caller=dict(call=row['call'],iteration=row['iteration'],time_s=row['old_time_s'],dt_s=row['dt_s'])
            caller.update(ids=ids.tolist(),required_leakoff_m3=g['required'].tolist(),upper_m3=g['cap'].tolist(),w_m=g['w'][ids].tolist(),
                          old_w_m=g['old'].w[ids].tolist(),p_pa=g['p'][ids].tolist())
            with (root/'row_checks.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(caller,allow_nan=False)+'\n')
        return original_rec(row)
    # The original record must be restored for release-consistent-supply teardown.
    owner=ctx.get('release_order')
    if owner is not None:owner.record_wrapper=spy_record
    supply.record=spy_record
    # Record provisional, never accepted, width guesses for the same historical old state.
    current=coupling.solve
    number=0
    def probe(fn,args,kwargs):
        dt=coupling.geometry.attempt["dt_s"]
        k=coupling.geometry.attempt["attempt"]
        old=args[1]
        if (root/'end_after_last_map').exists():
            raise RuntimeError('Probe ended after an independently logged trial')
        def observe(trial,*a,**kw):
            nonlocal number
            number+=1
            ids=old.EltRibbon
            res=fn(trial,*a,**kw)
            np.savez(root/f'probe_{number:03d}.npz',dt=dt,old_time=old.time,ids=ids,w=trial[ids],out=res[1].w[ids] if res[0]==1 else [],status=res[0],
                minimum_pressure_pa=float(min(res[1].pFluid[res[1].EltCrack])) if res[0]==1 else np.nan,attempt=k,accepted=False)
            return res
        return current(observe,args,kwargs)
    coupling.solve=probe


    if "g" in mode:
        coupling.decrease=False  # nonmonotone search of trial guesses only
        (root/'trial_policy.json').write_text(json.dumps(dict(unrelaxed_width_threshold=1.,require_monotonic_trials=False,original_coupling_and_end_guards=True),indent=2),'utf8')
