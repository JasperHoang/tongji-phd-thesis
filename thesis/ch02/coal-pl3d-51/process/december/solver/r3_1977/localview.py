from prepare import *
from verify import decode
import numpy as np
for d,i in [(1977,16808),(2073,13112)]:
    q=read(A.parent/f'r3_{d}/source/resume.json')
    fr=decode(P(q['parent']))
    m=fr.mesh;X,Y=m.CenterCoor[i];print('depth',d,'i=',i,'x y',X,Y)
    grid=np.where((abs(m.CenterCoor[:,0]-X)<=2.)&(abs(m.CenterCoor[:,1]-Y)<=1.5))[0]
    fill=np.zeros(m.NumberOfElts);fill[fr.EltChannel]=1;fill[fr.EltTip]=fr.FillF
    for j in grid:
        print(j,'r' if j in fr.EltRibbon else 't' if j in fr.EltTip else 'c' if j in fr.EltChannel else '-',*['%.6g'%v for v in [*m.CenterCoor[j],fill[j],fr.sgndDist[j],fr.w[j]*1.e6,fr.pFluid[j]/1.e6]])
    f=fr.Ffront;print(f[(abs(f[:,0]-X)<=1.6)&(abs(f[:,1]-Y)<=1.)])
