"""Geometric cross-check of finite, non-convex front feature projections at z1977.
No accepted states modified. Traces are independently polygonized with GEOS."""
from front51 import *
from shapely.geometry import box, LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize
import shapely as sh
from numpy.polynomial.legendre import leggauss
from collections import Counter
def poly(f):
    shapes=list(polygonize([LineString(q.reshape(2,2)) for q in f]))
    assert len(shapes)==1 and shapes[0].is_valid and not shapes[0].interiors
    return orient(shapes[0],1.)
def points(cell,n):
    x,g=leggauss(n);x=(1+x)/2.;g=g/2
    a,b=np.meshgrid(x,x);pts=[];weights=[]
    for t in sh.get_parts(sh.delaunay_triangles(cell)):
        v=np.asarray(t.exterior.coords)
        assert cell.covers(t)
        q=v[0]+a[...,None]*((v[1]-v[0])+(v[2]-v[1])*b[...,None])
        pts.append(q.reshape(-1,2));weights.append((2*t.area*np.outer(g,g)*a).ravel())
    XY=np.vstack(pts);w=np.hstack(weights);assert abs(w.sum()-cell.area)<1e-13
    return XY,w
def scan(old,state,path,dt,n=24,target=12504):
    m=state.mesh;x,y=m.CenterCoor[target];delta=np.array([m.hx,m.hy])/2
    p=np.load(path);idx=np.flatnonzero(p['front_cells']==target)
    if len(idx)!=1:return None
    oldpoly=poly(state.Ffront);domain=poly(p['front'])
    cell=domain.intersection(box(x-delta[0],y-delta[1],x+delta[0],y+delta[1]))
    if cell.geom_type!='Polygon' or not cell.equals(cell.convex_hull):return None
    own=p['front'][idx[0]].reshape(2,2)
    ring=np.asarray(domain.exterior.coords)
    j=next(i for i in range(len(ring)-1) if np.array_equal(own,ring[i:i+2]) or np.array_equal(own[::-1],ring[i:i+2]))
    X,w=points(cell,n)
    anchors=np.array([(j-1)%(len(ring)-1),j,(j+1)%(len(ring)-1)])
    a=ring[anchors];b=ring[anchors+1]
    d=b-a;u=np.einsum('sij,ij->si',X[:,None,:]-a,d)/(d*d).sum(1)
    pro=a+np.minimum(1.,np.maximum(0.,u))[:,:,None]*d
    ds=np.linalg.norm(pro-X[:,None,:],axis=2)
    k=np.arange(len(X));ii=np.argmin(ds,axis=1)
    zz=ds[k,ii];z=pro[k,ii]
    pt=sh.points(X)
    raw=sh.distance(pt,domain.exterior)
    err=abs(zz-raw)
    geosProjected=sh.get_coordinates(sh.get_point(sh.shortest_line(pt,domain.exterior),1))
    speed=sh.distance(sh.points(z),oldpoly.exterior)/dt
    speed0=sh.distance(sh.points(geosProjected),oldpoly.exterior)/dt
    endpoint=np.all((u<0)|(u>1)|(abs(ds-zz[:,None])>5e-13),axis=1)
    data=dict(path=str(path),parent=int(target),dt=dt,order=n,points=len(w),area=cell.area,minimum_speed=float(speed.min()),
           endpoint_weight=float(w[endpoint].sum()/w.sum()),maximum_nearest_distance_error=float(err.max()),
           maximum_projected_xy_error=float(np.max(np.linalg.norm(z-geosProjected,axis=1))),max_speed_error=float(abs(speed-speed0).max()),
           distance_to_tip_integral=float(w@zz),projected_speed_integral=float(w@speed),anchors=anchors.tolist(),
           new_ring_nonretreat=bool(domain.covers(oldpoly)))
    return data
if __name__=='__main__':
    root=W/'solver/r3_1977';p=root/'mc6/accepted_step_002'
    f=decode(p/'actual_native_candidate.npz');q=decode(p/'component_authority.npz')
    result=[]
    for run in sys.argv[1:]:
        d=root/run;plan=read(d/'plan.json');assert P(plan['source'])==p
        for file in sorted(d.glob('step_001/native_outer/map_*/pre_constitutive_geometry.npz')):
            for n in (16,32,64):
                data=scan(q,f,file,plan['maximum_requested_dt_s'],n)
                if data:
                    result.append(data)
                    if n==64:print(run,file.parent.name,{k:round(float(data[k]),12) for k in ['area','minimum_speed','endpoint_weight','maximum_nearest_distance_error','maximum_projected_xy_error','max_speed_error']})
    write(W/'work'/('endpoint_geometry_'+'_'.join(sys.argv[1:])+'.json'),result)

