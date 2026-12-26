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
