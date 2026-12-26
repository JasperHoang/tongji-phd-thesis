import numpy as np
from pathlib import Path
from make_branch import read,write
def ribbon_residual(folder):
    out=[]
    for d in sorted(folder.glob('map_*')):
        if not (d/'map_result.json').exists():continue
        result=read(d/'map_result.json')
        if not result.get('observed_snapshot'):continue
        rib=np.asarray(read(d/'fresh_geometry.json')['native_inversion_ribbon_ids'])
        with np.load(Path(result['observed_snapshot']).with_suffix('.npz')) as z:
            w=np.zeros(25921);np.add.at(w,z['parent_ids'],z['w'])
        with np.load(d/'fresh_map_inputs.npz') as z:x=z['trial_input_width']
        scale=1.e-10+1.e-3*np.maximum(np.maximum(abs(x[rib]),abs(w[rib])),1.e-8)
        Rs=(w[rib]-x[rib])/scale
        idx=np.argsort(-abs(Rs))[:6]
        assert max(abs(Rs))==result['unrelaxed_ribbon_R']
        out.append((x,w,rib,Rs))
        print(d.name,'R',max(abs(Rs)),'count>1',sum(abs(Rs)>1),'worst',[(int(rib[j]),round(float(Rs[j]),3)) for j in idx])
    if len(out)>=2:
        r=out[-1][-2];v1=out[-2][-1];v2=out[-1][-1]
        for i in np.argsort(-abs(v2))[:8]:
            p=r[i]; seq=[(float(x[p]*1e6),float(w[p]*1e6)) for x,w,*_ in out]
            a,b=seq[-2];c,d=seq[-1]
            print(int(p),[(round(v,7),round(z,7)) for v,z in seq], 'slope',(d-b)/(c-a) if c!=a else None)
if __name__=='__main__':
    import sys
    ribbon_residual(Path(sys.argv[1]))
