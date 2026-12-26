"""Use local opening trial values for the initial nonlinear guess only. Never change a mapped field."""
import sys,json,numpy as np
def install(ctx):
    root=ctx['output']; c=ctx['coupling'];base=c.solve
    depth=int(ctx['cfg']['injection_depth_m']);seen=set()
    ids=np.array([16485,16486,16487,16645,16649,16810] if depth==1977 else [12792,12793,13271,13272,13273,13274,13275])
    edge=sys.modules['incremental_edge_front']; reconstruct=edge.reconstruct_from_increment
    count=0
    def record(old,delta):
        nonlocal count
        count+=1
        if count<=45:np.save(root/f'delta_{count:03d}.npy',delta,allow_pickle=False)
        return reconstruct(old,delta)
    edge.reconstruct_from_increment=record
    c.backtracks=2
    def solve(original,args,kwargs):
        att=c.geometry.attempt;old=args[1]
        dt=float(att['dt_s']); k=int(att['attempt'])
        if dt<(.035 if depth==1977 else .006) and old.time==ctx['fracture'].time:
            raise RuntimeError('Closed bounded scan of candidate time steps')
        if k not in seen:
            seen.add(k)
            w=args[0].copy()
            if old.time==ctx['fracture'].time:
                if depth==1977:
                    w[ids]*=np.array([1.22,1.69,1.49,1.,1.,1.])
                else:
                    w[ids]=np.maximum(w[ids],np.array([1300.,2350.,35.,80.,230.,1050.,1800.])*1.e-6)
            args=(w,*args[1:])
        def traced(w,old,*a,**kw):
            status,fr=original(w,old,*a,**kw)
            row=dict(dt=dt,k=k,status=int(status),ids=ids.tolist(),input_um=np.round(w[ids]*1.e6,5).tolist(),delta_file=count,old=old.time)
            if status==1:
                ri=old.EltRibbon;r=(fr.w[ri]-w[ri])/(1.e-10+1.e-3*np.maximum(np.maximum(abs(w[ri]),abs(fr.w[ri])),1.e-8))
                idx=int(np.argmax(abs(r)));neg=fr.EltCrack[fr.pFluid[fr.EltCrack]<0]
                row.update(R=round(r[idx],5),worst=int(ri[idx]),output_um=np.round(fr.w[ids]*1.e6,5).tolist(),neg=neg.tolist(),min_p_MPa=float(fr.pFluid[fr.EltCrack].min())*1.e-6)
            with (root/'maps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            return status,fr
        return base(traced,args,kwargs)
    c.solve=solve
