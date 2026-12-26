import json, numpy as np
def install(ctx):
    root=ctx["output"];coupling=ctx['coupling']; base=coupling.solve
    coupling.backtracks=1
    def traced(original,args,kwargs):
        def log(w,old,*a,**k):
            status,fr=original(w,old,*a,**k)
            if status==1:
                ids=old.EltRibbon
                r=(fr.w[ids]-w[ids])/(1.e-10+1.e-3*np.maximum(np.maximum(abs(w[ids]),abs(fr.w[ids])),1.e-8))
                idx=np.argsort(abs(r))[-4:][::-1]
                neg=fr.EltCrack[fr.pFluid[fr.EltCrack]<0]
                row=dict(dt=fr.time-old.time,old=old.time,errors=[[int(i),round(float(v),4),round(w[i]*1.e6,4),round(fr.w[i]*1.e6,4)] for i,v in zip(ids[idx],r[idx])],neg=[[int(i),round(fr.pFluid[i]*1.e-6,5),round(fr.w[i]*1.e6,5)] for i in neg],newclosed=np.setdiff1d(fr.closed,old.closed).tolist())
                with (root/'maps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            return status,fr
        return base(log,args,kwargs)
    coupling.solve=traced
