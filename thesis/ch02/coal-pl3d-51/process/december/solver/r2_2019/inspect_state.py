from prepare import *
from verify import decode,asgrid
import numpy as np
for path in sys.argv[1:] or ['source/capture/checkpoint.npz']:
    fr=decode(A/path); print(fr.time,fr.mesh.hx,fr.mesh.hy,fr.mesh.nx,fr.mesh.ny,'closed',fr.closed)
    g=asgrid(fr,2019); f=g['fill_fraction']; ids=fr.EltTip
    print("n tips",len(ids),"nonzero tiny widths",sum(fr.w[ids]<1.e-8),"wmin",fr.w[ids].min())
    print('i  tip  fill  w_um  p_MPa  closed  age  x  z')
    for i in sorted(set([8958,14090,9874,9875,9876,8920,13929,9281,10037,10036,10035])|set(ids[np.argsort(fr.w[ids])[:6]])):
        print(i,i in ids,*[round(float(x),10) for x in [f[i],fr.w[i]*1e6,fr.pFluid[i]/1e6,int(i in fr.closed),fr.time-fr.Tarrival[i],g['x_m'][i],g['depth_m'][i]]])
    print(vars(fr).keys())
