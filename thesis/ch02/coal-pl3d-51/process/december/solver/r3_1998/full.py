"""Only extrapolate the first requested aperture argument. Retain exact mapped fields."""
import numpy as np,json
def install(ns,mode='u'):
    ns['coupling'].backtracks=1
    g=ns['coupling'];base=g.solve;root=ns['output'];seen=set()
    if 'u' in mode:
        import textwrap,inspect,types
        sch=ns['patch'].native.scheduler
        src=textwrap.dedent(inspect.getsource(type(sch).install))
        exp='is_balanced = proposed < remaining and proposed > remaining/2'
        assert src.count(exp)==1
        src=src.replace(exp,'is_balanced = False  # use proposed duration with original final cap')
        target=root/'schedule.py';target.write_text(src,'utf8')
        code=compile(src,str(target),'exec')
        for name in ('install','balanced'):code=next(c for c in code.co_consts if isinstance(c,types.CodeType) and c.co_name==name)
        assert code.co_freevars==sch.installed_wrapper.__code__.co_freevars
        sch.installed_wrapper.__code__=code
        (root/'unbalanced_timing.json').write_text(json.dumps(dict(request='full proposed dt within original limit, preserve snapshots, final cap and retry',dt=ns['args'].initial_dt)),'utf8')
    count=[0]
    def solve(fn,args,kwargs):
        att=g.geometry.attempt
        k=att['attempt']
        if (root.parent/(root.name+'.stop')).exists():raise RuntimeError('Orderly stop after last completed map')
        old=args[1];dt=att['dt_s']
        if k not in seen:
            if 'g' in mode and dt<.15 and ns['requested_target']-old.time>.22:raise RuntimeError('Small-step limit for single trial')
            seen.add(k)
            w=np.copy(args[0])
            args=(w,)+args[1:]
        def observe(trial,*a,**kw):
            if 'r' in mode and count[0]>1 and not (root/'progress.log').exists():
                raise RuntimeError('Both initial predictions rejected by geometry')
            count[0]+=1
            res=fn(trial,*a,**kw)
            ids=old.EltRibbon
            np.savez(root/f'try_{count[0]:03d}.npz',dt=dt,ids=ids,w=trial[ids],out=res[1].w[ids] if res[0]==1 else [],status=res[0])
            return res
        result=base(observe,args,kwargs)
        if result[0]==1:
            ids=old.EltRibbon; i=np.argmax(abs(g.last_input[ids]-g.last_output[ids])/(1.e-10+1.e-3*np.maximum(np.maximum(abs(g.last_input[ids]),abs(g.last_output[ids])),1.e-8)))
            with (root/'progress.log').open('a') as f:print(k,dt,g.last_residual,ids[i],g.last_input[ids[i]],g.last_output[ids[i]],min(result[1].pFluid[result[1].EltCrack]),file=f)
        return result
    g.solve=solve

