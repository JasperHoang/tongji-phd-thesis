"""Read-only examine all physical intersections around the 16808 tip."""
from endpoint1977 import *
sys.path.insert(0,str(S/'code/ssd_v15/upstream_v11'))
import incremental_edge_front as g
from shapely import STRtree
def check(label):
    p=W/'solver/r3_1977';parent=P(read(p/label/'plan.json')['source'])
    old=decode(parent/'actual_native_candidate.npz')
    m=old.mesh
    poly0=poly(old.Ffront);src=np.asarray(poly0.exterior.coords);segments=np.stack((src[:-1],src[1:]),axis=1)
    tree=STRtree([LineString(x) for x in segments])
    for path in sorted((p/label).glob('step_001/native_outer/map_*/geometry_failure_existing_fields.npz')):
        q=np.load(path);delta=q['fresh_geometry__delta']
        scale=max(m.hx,m.hy,np.max(abs(m.VertexCoor)),1.);max_delta=np.max(abs(delta[np.isfinite(delta)]));ev=g.interpolator(m,delta)
        print(label,path.parent.name)
        for cid in [16647,16648,16808,16809]:
            x,y=m.CenterCoor[cid]
            edges=m.VertexCoor[m.Connectivityedgesnodes]
            ids=np.where((np.max(abs(edges[:,:,0]-x),axis=1)<=.5)&(np.max(abs(edges[:,:,1]-y),axis=1)<=.25))[0]
            points=[];where=[]
            for k in ids:
                a,b=edges[k]
                d=ev(np.array([a,(a+b)/2,b]));roots=g.edge_roots(a,b,d,poly0,segments,tree,max_delta,scale)
                points.extend([u[1] for u in roots]);where.extend([k]*len(roots))
            if len(points):print(cid,' '.join('%d:(%.6f,%.6f)'%(k,u[0],u[1])for k,u in zip(where,points)))
if __name__=='__main__':
    for n in sys.argv[1:]:check(n)

