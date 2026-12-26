"""Anderson acceleration for initial guesses only. Original forward map and tests unchanged."""
import inspect,textwrap,json,time
import numpy as np

def install(ctx):
    coupling=ctx['coupling']
    root=ctx['output']
    controls=dict(relaxation=.58,depth=6,rank_cutoff=1.e-5,initial_guess_factor=1.,history_coefficient_limit=8.,trial_inputs_only=True)
    (root/'trial_controls.json').write_text(json.dumps(controls,indent=2),encoding='utf8')
    history=[]
    records=[]
    def trial(self,old,requested):
        if self.last_input is None:
            history.clear()
            records.clear()
            return old.w+controls['initial_guess_factor']*(requested-old.w)
        x=self.last_input.copy()
        r=requested-x
        ids=old.EltRibbon
        scale=1.e-10+1.e-3*np.maximum(np.maximum(abs(x[ids]),abs(requested[ids])),1.e-8)
        f=r[ids]/scale
        assert abs(float(np.max(abs(f)))-self.last_residual)<1.e-12
        history.append((x,r))
        if len(history)>controls["depth"]+1: history.pop(0)
        damping=controls['relaxation']
        guess=x+damping*r
        coefficient_norm=0.
        if len(history)>1:
            dr=np.diff(np.column_stack([v[ids] for _,v in history]),axis=1)
            coefs=np.linalg.lstsq(dr/scale[:,None],f,rcond=controls['rank_cutoff'])[0]
            coefficient_norm=float(np.linalg.norm(coefs))
            if coefficient_norm<=controls['history_coefficient_limit']:
                for a,(x0,r0),(x1,r1) in zip(coefs,history,history[1:]):
                    guess-=a*((x1-x0)+damping*(r1-r0))
        if not np.all(np.isfinite(guess)): raise ValueError('nonfinite trial')
        # Projection affects only the next trial argument, never any accepted array.
        bad=guess<0
        guess[bad]=x[bad]+damping*r[bad]
        idx=np.argsort(abs(f))[-6:]
        info=dict(k=len(records)+1,attempt=int(self.key[0]),dt_s=float(self.key[2]),ribbon_ids=ids[idx].tolist(),
            scaled=f[idx].tolist(),norm=float(np.linalg.norm(f)),projected=int(bad.sum()),coefficient_norm=coefficient_norm)
        records.append(info)
        with (root/'accelerator.jsonl').open('a',encoding='utf8') as stream: stream.write(json.dumps(info,allow_nan=False)+'\n')
        return guess
    # Insert only after checking identity of the native input. Keep all convergence
    # and retry logic of the historical adapter including the unrelaxed residual.
    source=textwrap.dedent(inspect.getsource(type(coupling).solve))
    key='    anchor = np.array(old.w if self.last_input is None else self.last_input, copy=True)'
    assert source.count(key)==1
    source=source.replace(key,'    requested = accelerated_trial(self, old, requested)\n'+key)
    target=root/'effective_trial.py'
    target.write_text(source,encoding='utf8')
    module=dict(type(coupling).solve.__globals__,accelerated_trial=trial)
    exec(compile(source,str(target),'exec'),module)
    coupling.solve=module['solve'].__get__(coupling)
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
    owner=ctx.get('release_supply')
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

