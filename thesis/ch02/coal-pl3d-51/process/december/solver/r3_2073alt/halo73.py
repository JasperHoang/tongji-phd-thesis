"""Fill extra FMM interpolation support only. Every previously finite increment must be bit-identical.
Newly evaluable mesh edges require a no-root certificate using distance and a piecewise-linear bound.
The original implicit front, root finder, original-band membership check and all acceptance criteria remain enabled.
"""
import hashlib,json,sys
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize

def hash_array(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def require(ok,error,text):
    if not ok:raise error(text)
def extend(old,delta,edge,fr,root,index):
    fail=edge.UnsupportedGeometry
    assert fr['old'] is old and np.shares_memory(fr['delta'],delta)
    phi=fr['phi'];base=fr['base'];geom=fr['self']
    old_mask=np.isfinite(delta);assert np.array_equal(old_mask,np.isfinite(phi)&np.isfinite(base))
    mesh=old.mesh
    trial=phi.copy();ref=base.copy();result=delta.copy()
    ribbon=old.EltRibbon
    channel=np.zeros_like(old_mask);channel[old.EltChannel]=True
    assert old_mask[ribbon].all()
    current=old_mask.copy()
    old_max=float(np.max(abs(delta[current])))
    eps=512*np.finfo(float).eps*max(mesh.hx,mesh.hy,float(np.max(abs(mesh.VertexCoor))),1.)
    poly,=polygonize([LineString(e.reshape(2,2)) for e in old.Ffront])
    assert poly.is_valid and not poly.interiors
    points=mesh.VertexCoor[mesh.Connectivityedgesnodes]
    distance=shapely.distance(shapely.linestrings(points),poly.boundary)
    ids=np.flatnonzero(distance<=old_max+eps)
    coords=np.stack([points[ids,0],points[ids].mean(axis=1),points[ids,1]],axis=1)
    def sample(x):return edge.interpolator(mesh,x)(coords.reshape(-1,2)).reshape(-1,3)
    before=sample(delta);extra=~np.isfinite(before).all(axis=1)
    require(np.any(extra),fail,'No missing edge interpolation found on replay')
    finite_old=np.isfinite(before)
    def advance(x,fresh,mask):
        for sign in (1,-1):
            domain=(~channel if sign==1 else channel).copy()
            domain[ribbon]=True
            boundary=np.flatnonzero(mask&domain)
            new=fresh[domain[fresh]]
            if not len(new):continue
            f=geom.extended.fmm(mesh)
            f.solveFMM((sign*x[boundary],boundary),np.unique(np.r_[boundary,new]),mesh)
            require(np.array_equal(sign*f.LS[boundary],x[boundary]),fail,'Extra FMM solve did not preserve fixed boundary')
            x[new]=sign*f.LS[new]
    for ring in range(1,5):
        neighbors=np.unique(mesh.NeiElements[np.flatnonzero(current)].ravel())
        neighbors=neighbors[(neighbors>=0)&(neighbors<len(current))]
        fresh=neighbors[~current[neighbors]]
        require(len(fresh)>0,fail,'No connected FMM cells to evaluate')
        try:
            advance(trial,fresh,current);advance(ref,fresh,current)
        except ValueError as e:raise fail('Extra FMM band connectivity failed: '+str(e)) from e
        result[fresh]=trial[fresh]-ref[fresh];current[fresh]=True
        require(np.all(np.isfinite(result[fresh])),fail,'Nonfinite result in extended FMM band')
        require(np.max(result[fresh])<=fr['numerical_bound'],fail,'Additional FMM point would imply a positive increment')
        require(np.max(np.abs(result[fresh]))<=old_max+eps/4,fail,'Extra FMM values increase the displacement bound')
        after=sample(result)
        if np.isfinite(after).all():break
    else:raise fail('Insufficient finite extra FMM support after four rings')
    require(hash_array(result[old_mask])==hash_array(delta[old_mask]),fail,'Previously finite increments changed')
    require(hash_array(after[finite_old])==hash_array(before[finite_old]),fail,'Previously finite edge samples changed')
    margin=distance[ids[extra]]-np.max(np.abs(after[extra,:]),axis=1)
    require(float(margin.min())>eps,fail,'New interpolation support could affect an actual contour crossing')
    note=dict(map_index=index,old_time_s=float(old.time),dt_s=geom.active['dt_s'],support_rings=ring,
        prior_finite_cells=int(old_mask.sum()),extra_cells=int(np.count_nonzero(current&~old_mask)),
        prior_delta_sha256=hash_array(delta[old_mask]),retained_delta_sha256=hash_array(result[old_mask]),
        old_samples_identical=True,old_samples_max_change_m=float(np.max(abs(after[finite_old]-before[finite_old]))),
        old_max_abs_increment_m=old_max,extra_edges=int(extra.sum()),minimum_proven_crossing_clearance_m=float(margin.min()),
        check_bound_m=eps,newly_evaluated_edges_strictly_root_free=True,all_native_geometry_guards_active=True)
    np.savez(root/f'support_{index:03d}.npz',delta_before=delta,delta_after=result,old_front=old.Ffront,
             distances_m=distance[ids[extra]],after_samples_m=after[extra],edge_ids=ids[extra])
    with (root/'fmm_band.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(note,allow_nan=False)+'\n')
    return result
def reconstruct(edge,original,old,delta,frame,root,index):
    try:return original(old,delta)
    except edge.UnsupportedGeometry as e:
        if str(e)!='FMM increment not finite on possible-front edge':raise
    extended=extend(old,delta,edge,frame,root,index)
    return original(old,extended)
