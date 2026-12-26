"""Optional exact proof on the native diagonal with unchanged interpolated increments.
A strictly positive function on a continuous closed segment is required. Return no modified data.
"""
from fractions import Fraction as F
import numpy as np
from offline_multichord import vec, num, grid, inside, segment_distance2, point_distance2
def dry_bound(a,b,segments,mesh,delta,depth=12):
    rr=[u for u,v in segments]+[segments[-1][1]]
    if inside(a,rr) or inside(b,rr):raise ValueError("Both endpoints must lie outside the old front")
    lower=min(segment_distance2(a,b,c,d) for c,d in segments)
    if lower<=0:raise ValueError("Original diagonal intersects prior fracture")
    xx,yy,z=grid(mesh,delta)
    axes=[[num(x) for x in raw] for raw in [xx,yy]]
    def at(t):return tuple(x+t*(y-x) for x,y in zip(a,b))
    cuts={F(0),F(1)}
    for x,y,axis in zip(a,b,axes):
        if x!=y:cuts.update((v-x)/(y-x) for v in axis if min(x,y)<v<max(x,y))
    cuts=sorted(cuts)
    records=[]
    def part(t0,t1,maxdepth):
        tm=(t0+t1)/2
        i,j=[sum(q<=v for q in axis)-1 for axis,v in zip(axes,at(tm))]
        assert 0<=i<len(xx)-1 and 0<=j<len(yy)-1
        w=z[j:j+2,i:i+2]
        if not np.isfinite(w).all():raise ValueError("No finite increment at all interpolation nodes")
        (p00,p01),(p10,p11)=[tuple(num(v) for v in row) for row in w]
        def increment(s):
            location=at(s)
            u,v=[(x-axis[idx])/(axis[idx+1]-axis[idx]) for x,axis,idx in zip(location,axes,[i,j])]
            assert F(0)<=u<=1 and F(0)<=v<=1
            return (1-v)*((1-u)*p00+u*p01)+v*((1-u)*p10+u*p11)
        # On this piece the bilinear field is exactly A*r^2 + B*r + C for 0 <= r <= 1.
        L,M,R=[increment(t) for t in [t0,tm,t1]]
        A=2*(L+R-2*M);B=R-L-A
        lo=min(L,R)
        if A>0 and 0<-B<2*A:lo=min(lo,L-B*B/(4*A))
        u,v=at(t0),at(t1)
        dist=lower
        if lo<0 and dist<=lo*lo:
            dist=min(segment_distance2(u,v,c,d) for c,d in segments)
        if dist>0 and (lo>=0 or dist>lo*lo):
            records.append(dict(t=[str(t0),str(t1)],patch_ij=[i,j],increment_lower=str(lo),distance2_lower=str(dist),
                squared_margin=str(dist-min(lo,F(0))**2)))
            return
        for t,inc in ((t0,L),(tm,M),(t1,R)):
            if inc<0 and min(point_distance2(at(t),c,d) for c,d in segments)<=inc**2:
                raise ValueError("A dry-separator point fails the exact positive sign test at t="+str(t))
        if maxdepth<=0:raise ValueError("Inconclusive exact dry-separator proof")
        part(t0,tm,maxdepth-1);part(tm,t1,maxdepth-1)
    for l,r in zip(cuts,cuts[1:]):part(l,r,depth)
    assert F(records[0]['t'][0])==0 and F(records[-1]['t'][1])==1
    assert all(x['t'][1]==y['t'][0] for x,y in zip(records,records[1:]))
    assert min(F(r['squared_margin']) for r in records)>0
    return dict(exact_piecewise_dry=True,method='Rational interpolation patches and exact finite segment bounds',
                source_separator_distance2=str(lower),parts=records)

