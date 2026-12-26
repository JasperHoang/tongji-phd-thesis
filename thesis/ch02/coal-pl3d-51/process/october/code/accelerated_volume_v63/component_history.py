"""Offline exact component lineage; never manufactures a PDE solution.

The birth clock is conditional on the explicitly stated linear-in-step
level-set path psi(s)=signed_distance(old_front)+s*delta. It is an exact
crossing of that path, not a claim that native constant-speed Carter uses it.
"""
from fractions import Fraction
from math import isqrt
import hashlib
import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import polygonize
from component_interfaces import components_in_cell
from offline_multichord import vec, num, inside, point_distance2, increment


def array_identity(value):
    a=np.asarray(value)
    if a.dtype.hasobject:raise ValueError('Object arrays cannot be certified')
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())


def rounded_sqrt_interval(q,bits=384):
    if q<0:raise ValueError('Negative squared distance')
    scale=1<<bits;k=isqrt((q.numerator*scale*scale)//q.denominator)
    low=Fraction(k,scale)
    return low,low if low*low==q else Fraction(k+1,scale)


def new_corner_birth(old_polygon,point,mesh,delta,old_time,dt):
    if not np.isfinite(old_time) or not np.isfinite(dt) or dt<=0:raise ValueError('Invalid source time')
    ring=[vec(p) for p in old_polygon.exterior.coords];p=vec(point)
    if inside(p,ring):raise ValueError('Birth corner was already wet')
    distances=[point_distance2(p,a,b) for a,b in zip(ring[:-1],ring[1:])]
    d2=min(distances);inc=increment(p,mesh,delta)
    if d2<=0 or inc>=0 or d2>=inc*inc:raise ValueError('No strict new wet-corner crossing in this step')
    lo,hi=rounded_sqrt_interval(d2);tau=(lo/(-inc),hi/(-inc))
    times=tuple(num(old_time)+num(dt)*s for s in tau)
    if not (0<tau[0]<=tau[1]<1) or float(times[0])!=float(times[1]):
        raise ValueError('Birth time has no unique certified binary64 rounding')
    value=float(times[0])
    if not old_time<value<old_time+dt:raise ValueError('Birth clock is not representable inside step')
    return dict(time_s=value,time_hex=value.hex(),fraction_of_step_interval=list(map(str,tau)),
        time_rational_interval=list(map(str,times)),old_distance_squared=str(d2),delta_rational=str(inc),
        nearest_old_segment_indices=[i for i,x in enumerate(distances) if x==d2],zero_point=list(map(float,p)),
        conditional_kinematics='psi(s)=true_signed_distance(old_front)+s*bilinear(delta), 0<=s<=1',
        native_constant_velocity_Carter_equivalence_proved=False)


def initial_component_lineage(old,delta,dt,components,planes):
    """Lossless migration for one previous wet component per split parent.

    The old whole-cell-average width/history stays wholly with its actual
    overlapping descendant. A newborn gets zero previous storage/history,
    no invented previous pressure, and no copied Carter exposure clock.
    Merges or a previously split state need explicit prior sidecar lineage.
    """
    if len(components)!=len(planes):raise ValueError('Component plane mismatch')
    polygons=list(polygonize([LineString(x.reshape(2,2)) for x in old.Ffront]))
    if len(polygons)!=1 or not polygons[0].is_valid or polygons[0].interiors:raise ValueError('Unsupported old front')
    oldpoly=polygons[0];mesh=old.mesh;rows=[]
    for parent in dict.fromkeys(x.parent_cell for x in components):
        c=mesh.CenterCoor[parent];rectangle=box(c[0]-mesh.hx/2,c[1]-mesh.hy/2,c[0]+mesh.hx/2,c[1]+mesh.hy/2)
        prior=components_in_cell(parent,oldpoly,rectangle)
        if len(prior)!=1:raise ValueError('Need exactly one old component or explicit previous component lineage')
        indices=[i for i,x in enumerate(components) if x.parent_cell==parent]
        descendants=[i for i in indices if components[i].polygon.intersection(prior[0].polygon).area>0]
        if len(descendants)!=1 or not components[descendants[0]].polygon.covers(prior[0].polygon):
            raise ValueError('Old component split, merged or retreated; cannot distribute its saved history')
        oldtip=np.flatnonzero(old.EltTip==parent)
        if len(oldtip)!=1:raise ValueError('Source must have one saved tip descriptor')
        prior_zero=int(old.ZeroVertex[int(oldtip[0])])
        for i in indices:
            component=components[i];plane=planes[i]
            if plane['parent_cell']!=parent or plane['component_index']!=component.component_index:
                raise ValueError('Plane belongs to another component')
            inherited=i==descendants[0]
            if inherited and int(plane['zero_vertex'])!=prior_zero:
                raise ValueError('Old zero vertex changed; an explicit exposure remap is required')
            birth=None if inherited else new_corner_birth(oldpoly,plane['zero_point'],mesh,delta,old.time,dt)
            row=dict(parent_cell=parent,component_index=component.component_index,
                prior_component_exists=inherited,prior_component_index=0 if inherited else None,
                old_volume_m3=float(old.w[parent]*mesh.EltArea) if inherited else 0.,
                old_whole_parent_average_width_m=float(old.w[parent]) if inherited else 0.,
                width_history_whole_parent_average_m=float(old.wHist[parent]) if inherited else 0.,
                old_last_leakoff_m3=float(old.LkOff[parent]) if inherited else 0.,
                old_pressure_pa=float(old.pFluid[parent]) if inherited else None,
                old_closed=bool(parent in old.closed) if inherited else False,
                source_zero_arrival_s=float(old.TarrvlZrVrtx[parent]) if inherited else None,
                zero_arrival_s=float(old.TarrvlZrVrtx[parent]) if inherited else birth['time_s'],
                source_channel_mean_arrival_s=float(old.Tarrival[parent]) if inherited and np.isfinite(old.Tarrival[parent]) else None,
                birth=birth,zero_vertex=int(plane['zero_vertex']),old_component_geometry_sha256=hashlib.sha256(prior[0].polygon.wkb).hexdigest() if inherited else None,
                component_geometry_sha256=hashlib.sha256(component.polygon.wkb).hexdigest())
            if not np.isfinite(row['zero_arrival_s']):raise ValueError('Missing inherited zero-vertex exposure')
            rows.append(row)
        descendants_rows=[x for x in rows if x['parent_cell']==parent]
        if sum(x['old_volume_m3'] for x in descendants_rows)!=float(old.w[parent]*mesh.EltArea):raise ValueError('Old storage changed')
        if sum(x['old_last_leakoff_m3'] for x in descendants_rows)!=float(old.LkOff[parent]):raise ValueError('Old leakoff changed')
    return dict(old_time_s=float(old.time),old_time_hex=float(old.time).hex(),dt_s=float(dt),dt_hex=float(dt).hex(),
        source_front=array_identity(old.Ffront),source_delta=array_identity(delta),
        source_cell_fields={k:array_identity(getattr(old,k)) for k in ('w','wHist','pFluid','Tarrival','TarrvlZrVrtx','LkOff','EltTip','ZeroVertex','closed')},
        inherited_global_LkOffTotal_m3=float(old.LkOffTotal),
        per_component_cumulative_leakoff_before_migration=None,
        cumulative_leakoff_note='Original source has global LkOffTotal only; no invented split of past cumulative leakage.',
        rows=rows,physical_solution_created=False,accepted_scientific_state=False,
        remaining='Review component motion/Carter consistency and solve independent pressures before constructing a new physical state.')
