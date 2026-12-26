"""Independent GEOS quadrature for the spatial Carter ledger on the difficult front patches."""
from endpoint1977 import *
def integrate(slabs,t,u,coeff,n):
    x,w=leggauss(n);x=(1+x)/2.;w/=2
    q,s=np.meshgrid(x,x,indexing='ij')
    total=0.
    for row in slabs:
        a=float.fromhex(row['old_time_hex']);b=float.fromhex(row['dt_hex'])
        end=a+b;assert 0<b and end<=u and (t==a or end<=t)
        v0=LineString(row['old_ring']);v1=LineString(row['new_ring'])
        for tri in np.asarray(row['triangles']):
            A=Polygon(tri).area
            r=((1-q*q)[...,None]*((1-s[...,None])*(tri[1]-tri[0])+s[...,None]*(tri[2]-tri[0])))
            points=sh.points((tri[0]+r).reshape(-1,2))
            z=sh.distance(points,v0);y=sh.distance(points,v1);assert np.all(y+z>0)
            age=b*y/(z+y)
            curr=np.sqrt(u-end+age);prev=np.zeros_like(curr) if t==a else np.sqrt(t-end+age)
            weight=(np.outer(w,w)*4*A*q*(1-q*q)).ravel()
            total+=weight@(curr-prev)
    return 2*coeff*total
def check(state):
    authority=decode(state/'component_authority.npz');index=state.name[-3:]
    maps=state.parent/('step_'+index)/'native_outer'
    stamp=sorted(maps.glob('map_*/fresh_map_inputs.npz'))[-1]
    mapdata=np.load(stamp);pot=mapdata['Carter_potential']
    cert=authority.exact_supply_certificate
    assert hashlib.sha256(pot.tobytes()).hexdigest()==cert['potential_Carter_sha256']
    ev=read(stamp.parent/'polygon_U1_integral_evidence.json')
    prev=cert['old_time_s'];t=cert['time_s']
    details=[]
    for i,row in zip(authority.spatial_nodes,authority.spatial_arrivals):
        pid=row['parent_cell'];assert pid==authority.parent_ids[i]
        if pid not in {10061,10062,11359,11520,12504,16808}:continue
        parts=[Polygon(p['patch_ring']) for p in row['slabs']]
        union=sh.union_all(parts);active=Polygon(authority.component_rings[i])
        assert union.equals(active) and abs(sum(p.area for p in parts)-active.area)<1.e-12
        c=ev.get(str(i),{}).get('material',{}).get('Cprime')
        if c is None and pid in {10061,10062} and i in authority.EltChannel:
            evidence=read(stamp.parent/'native_transition_evidence.json')[str(i)]
            assert evidence['parent']==pid and evidence['complete_disjoint_coverage']
            assert evidence['actual_potential_m3']==pot[i] and evidence['old_pressure_above_pore']
            assert len(evidence['all_slabs'])==len(row['slabs'])
            c=evidence['Carter_Cprime']
        reference=None;alt=None
        if c is not None and pot[i]>0:
            reference=integrate(row['slabs'],prev,t,c,32);alt=integrate(row['slabs'],prev,t,c,48)
            assert abs(reference-pot[i])<1e-14,(pid,reference,pot[i])
        details.append(dict(parent=int(pid),node=int(i),ledger_parts=len(parts),full_cell=bool(i in authority.EltChannel),
            wet_area_m2=active.area,cap_m3=float(pot[i]),actual_m3=float(authority.LkOff[i]),GEOS32_m3=reference,GEOS48_m3=alt))
    assert len(details)>0
    print(state.parent.name,state.name,len(details),'max error',max(abs(r['GEOS32_m3']-r['cap_m3']) for r in details if r['GEOS32_m3']!=None))
    write(W/'work'/('ledger77_'+state.parent.name+'_'+index+'.json'),dict(record=str(state),accepted_sha256=sha(state/'COMMITTED.json'),segments=details))
if __name__=='__main__':
    p=W/'solver/r3_1977'
    for arg in sys.argv[1:]:
        for sub in sorted((p/arg).glob('accepted_step_*')):check(sub)

