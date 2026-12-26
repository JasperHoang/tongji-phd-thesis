"""Observe the original nonlinear supply and front trials, with no state edits."""
import numpy as np,json,textwrap,inspect,sys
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
            if res[0]==1:
                fr=res[1]
                full=np.setdiff1d(fr.EltChannel,old.EltChannel)
                outside=np.setdiff1d(full,np.unique(old.mesh.NeiElements[old.EltTip].ravel()))
                row=dict(map=number,attempt=k,dt=dt,old_time=old.time,min_pressure=float(fr.pFluid[fr.EltCrack].min()),
                     newly_full=full.tolist(),outside=outside.tolist(),native_controller_decides=True)
                with (root/'front_observer.jsonl').open('a',encoding='utf8') as fd:
                    fd.write(json.dumps(row,allow_nan=False)+'\n')
            np.savez(root/f'probe_{number:03d}.npz',dt=dt,old_time=old.time,ids=ids,w=trial[ids],out=res[1].w[ids] if res[0]==1 else [],status=res[0],
                minimum_pressure_pa=float(min(res[1].pFluid[res[1].EltCrack])) if res[0]==1 else np.nan,attempt=k,accepted=False)
            return res
        return current(observe,args,kwargs)
    coupling.solve=probe


    coupling.decrease=False
    edge=sys.modules['incremental_edge_front']
    original_edge=edge.reconstruct_from_increment
    index=0
    def trace_edge(old,delta):
        nonlocal index
        index+=1
        np.save(root/f'delta_{index:03d}.npy',delta,allow_pickle=False)
        import halo73
        return halo73.reconstruct(edge,original_edge,old,delta,sys._getframe(1).f_locals,root,index)
    edge.reconstruct_from_increment=trace_edge
    base=coupling.solve
    starts=set()
    def seed(fn,args,kwargs):
        k=coupling.geometry.attempt['attempt']
        old=args[1]
        if k not in starts:
            starts.add(k)
            w=args[0].copy()
            if old.time==ctx['fracture'].time:
                with np.load(root.parent/'band/probe_004.npz') as guess:
                    assert int(guess['status'])==1 and float(guess['minimum_pressure_pa'])>0 and not bool(guess['accepted'])
                    ids=old.EltRibbon
                    assert np.array_equal(guess['ids'],ids) and abs(old.time-float(guess['old_time']))<1.e-10
                    dt=float(coupling.geometry.attempt['dt_s'])
                    exponent=float(mode.split('_')[1])
                    fac=min(1.42,(dt/float(guess['dt']))**exponent)
                    w[ids]=old.w[ids]+fac*(guess['out']-old.w[ids])
                    with (root/'warm_inputs.jsonl').open('a',encoding='utf8') as fd:
                        fd.write(json.dumps(dict(dt=dt,reference='band/probe_004.npz',timing_factor=fac,exponent=exponent,only_initial_trial=True))+'\n')
            args=(w,*args[1:])
        return base(fn,args,kwargs)
    coupling.solve=seed
    # Alternate schedule only. Use the duration proposed by the native controller,
    # capped at the next original scheduled target. Preserve all attempt checks.
    import types
    sch=ctx['patch'].native.scheduler
    wrapper=sch.installed_wrapper
    code=textwrap.dedent(inspect.getsource(type(sch).install))
    expression='is_balanced = proposed < remaining and proposed > remaining/2'
    assert code.count(expression)==1
    code=code.replace(expression,'is_balanced = False  # forward the native proposed duration with original final cap')
    path=root/'effective_schedule.py'
    path.write_text(code,encoding='utf8')
    outer=compile(code,str(path),'exec')
    install_code=next(v for v in outer.co_consts if isinstance(v,types.CodeType) and v.co_name=='install')
    body=next(v for v in install_code.co_consts if isinstance(v,types.CodeType) and v.co_name=='balanced')
    assert body.co_freevars==wrapper.__code__.co_freevars
    wrapper.__code__=body
    (root/'schedule_scope.json').write_text(json.dumps(dict(change='omit optional remaining/2 split only',controller_proposal_retained=True,all_physical_guards_and_final_time_active=True)),encoding='utf8')





