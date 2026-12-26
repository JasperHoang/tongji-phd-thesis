"""Independent 48-order quadrature on actual finite features against full GEOS rings."""
from endpoint1977 import *
from fractions import Fraction
path=W/'solver/r3_1977'
sys.path.insert(0,str(path))
import prepare_real_runtime as runtime
from newborn_closure import TipMaterial, moment_power
def replay(base,report,dt,n=48):
    previous=decode(base/'actual_native_candidate.npz')
    old=poly(previous.Ffront)
    geom=np.load(report.with_name('pre_constitutive_geometry.npz'))
    new=poly(geom['front']);assert new.covers(old)
    records=[]
    for j,ev in read(report).items():
        proof=ev['proof']
        if 'projection_cells' not in proof:continue
        target=ev['parent']
        a,b=previous.mesh.CenterCoor[target];dx=previous.mesh.hx/2;dy=previous.mesh.hy/2
        area=new.intersection(box(a-dx,b-dy,a+dx,b+dy)).area
        mat=TipMaterial(**ev['material']);ell=ev['l'];order=ev['quadrature_order']
        gx,gw=leggauss(n);x=(gx+1)/2;w=gw/2
        cells=proof['proof_cells'];tot=0.;parts=[];fullarea=0.
        tris=[dict(vertices=[c['vertices'][0],c['vertices'][i],c['vertices'][i+1]]) for c in cells for i in range(1,len(c['vertices'])-1)]
        for tri in tris:
            v=np.array([[float(Fraction(c)) for c in row] for row in tri['vertices']])
            patch=Polygon(v);fullarea+=patch.area;parts.append(patch)
            if patch.area==0:continue
            arg=np.argsort(sh.distance(sh.points(v),new.exterior))
            z=v[arg]
            one=sh.distance(sh.Point(z[1]),new.exterior)>1.e-10
            if not one:z=z[::-1]
            # The integration point ordering and grading are independent of the native map.
            u,s=np.meshgrid(x,x);t=u**3 if one else 1-u**3
            pt=z[0]+t[...,None]*(z[1]-z[0]+s[...,None]*(z[2]-z[1]))
            coords=sh.points(pt.reshape(-1,2));endpoints=sh.get_point(sh.shortest_line(coords,new.exterior),1)
            dep=sh.distance(coords,new.exterior)
            vels=sh.distance(endpoints,old.exterior)/dt
            assert np.all(vels>0) and np.all(dep>=0)
            weights=(6*patch.area*t*u*u*np.outer(w,w)).ravel()
            assert abs(weights.sum()-patch.area)<1e-13
            values=np.empty(len(dep))
            for i,(depth,speed) in enumerate(zip(dep,vels)):
                C,k=moment_power(runtime.volume_integral.MomentsTipAssympGeneral,ell,float(speed),mat)
                values[i]=C*(float(depth)/ell)**k
            tot+=weights@values
        assert abs(area-fullarea)<1.e-12
        rel=abs(tot/ev['volume_m3']-1.)
        records.append(dict(file=str(report),file_sha256=sha(report),parent=target,order=n,native_order=order,
                    native_volume_m3=ev['volume_m3'],integral_m3=float(tot),relative_delta=float(rel),area_m2=area,area_difference_m2=abs(area-fullarea)))
    return records
if __name__=='__main__':
    run=path/sys.argv[1];old=P(read(run/'plan.json')['source'])
    if len(sys.argv)==3:
        file=run/sys.argv[2]/'polygon_U1_integral_evidence.json'
        print([(r['parent'],r['relative_delta']) for r in replay(old,file,read(run/'plan.json')['maximum_requested_dt_s'])])
    else:
        records=[]
        for p in sorted(run.glob('accepted_step_*')):
            ix=p.name[-3:]
            step=run/('step_'+ix);dt=decode(p/'actual_native_candidate.npz').time-decode(old/'actual_native_candidate.npz').time
            file=sorted(step.glob('native_outer/map_*/polygon_U1_integral_evidence.json'))[-1]
            records+=replay(old,file,dt);old=p
        write(W/'work'/('quadrature1977_'+sys.argv[1]+'.json'),records);print([(s['parent'],s['relative_delta']) for s in records])

