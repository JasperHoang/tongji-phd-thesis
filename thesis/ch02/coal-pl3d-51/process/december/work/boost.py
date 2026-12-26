"""Only extrapolate the first requested aperture argument. Retain exact mapped fields."""
import numpy as np,json
def install(ns,mode):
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
            if 'b' in mode and dt<.052 and ns['requested_target']-old.time>.20:raise RuntimeError('Diagnostic large-step experiment ended')
            seen.add(k)
            w=np.copy(args[0])
            if 'b' in mode:
                x,y=old.mesh.CenterCoor.T
                w*=1+np.minimum(.42,dt*.7)*np.exp(-((x+8.5)**2+(y-.5)**2)/4.)
            if 'h' in mode and dt>.11:
                u=(dt/.9163)**.55
                x,y=old.mesh.CenterCoor.T
                w[old.EltRibbon]+=u*.00029*np.exp(-((x[old.EltRibbon]+8.5)**2+(y[old.EltRibbon]-.5)**2)/8.)
                for j,target in {12952:1000,13434:1660,13435:1840,13114:1570,12789:480,12790:935,13275:1840}.items():
                    w[j]=old.w[j]+u*(target*1.e-6-old.w[j])
            if 'h' in mode and dt<.25:raise RuntimeError('Long probe with new initial aperture ended')
            if 'p' in mode:
                if dt<.070 and ns['requested_target']-old.time>.13:raise RuntimeError('Intermediate-step test finished')
                if abs(old.time-72.06588976860169)<1.e-8:
                    if dt<.47:
                        ref=np.load(root.parent/'probe/try_009.npz')
                        ids=ref['ids'];w[ids]+=min(1.,dt/.458147)**.83*(ref['out']-old.w[ids])
                    else:
                        ref=np.load(root.parent/'probe/try_002.npz')
                        ids=ref['ids'];w[ids]=ref['out']
                        w[12789]=.00031;w[13594]=.00155;w[13754]=.00150
            if 'g' in mode and dt<.10 and ns['requested_target']-old.time>.22:raise RuntimeError('Small step stalled')
            if 'u' in mode and old.time<73.7:
                if dt<.74:raise RuntimeError('Full step probe finished')
                if 'r' in mode:
                    ref=np.load(root.parent/'large1/try_010.npz');ids=ref['ids']
                    common,idx,idx2=np.intersect1d(old.EltRibbon,ids,return_indices=True)
                    w[common]=np.maximum(1e-8,old.w[common]+(ref['out'][idx2]-old.w[common])*dt**.86)
                    w[common[ref['out'][idx2]<1.01e-8]]=1e-8
                    w[11685]=max(1.e-8,ref['out'][ids==11685][0]-(1.-dt)*.00024)
                    if 'n' in mode:
                        lo=np.load(root.parent/'pred1/try_003.npz')
                        assert np.array_equal(lo['ids'],ids)
                        ratio=(dt-.884)/.116
                        w[common]=np.maximum(1.e-8,(1-ratio)*lo['out'][idx2]+ratio*ref['out'][idx2])
                    if 'i' in mode:w[common]=w[common]*.976
                if 'y' in mode:
                    ref=np.load(root.parent/'cross/try_001.npz');ids=ref['ids']
                    common,idx,idx2=np.intersect1d(old.EltRibbon,ids,return_indices=True)
                    w[common]=ref['out'][idx2]
                    w[11684]=.00020;w[11685]=.00008;w[11686]=.00003
                    w[14880]=.00056;w[14881]=.00082
                    w[15043]=.0012;w[15204]=.00119
                if 'k' in mode:
                    ref=np.load(root.parent/'cross/try_004.npz');ids=ref['ids']
                    assert np.array_equal(ids,old.EltRibbon)
                    w[ids]=np.maximum(1.e-8,old.w[ids]+(ref['out']-old.w[ids])*(dt/float(ref['dt']))**.60)
                    w[11684]=.00026;w[11685]=.00007;w[11686]=.000015
                    w[14880]=.00061;w[14881]=.00089;w[15043]=.0013;w[15204]=.0014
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

