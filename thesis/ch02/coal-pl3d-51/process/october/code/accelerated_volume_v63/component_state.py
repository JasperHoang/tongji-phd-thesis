"""Complete component sidecar and supply audit primitives; no solver hooks.

An original full-state NPZ and its original schema are embedded byte-for-byte.
Separate component pressure is authoritative for split cells. This format is
an offline candidate format, never accepted by the legacy Fracture exporter.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from component_history import array_identity

FLOAT_FIELDS=('volume_m3','old_volume_m3','pressure_pa','leakoff_m3','Carter_potential_m3',
 'source_rate_m3_s','zero_arrival_s','width_history_whole_parent_average_m',
 'front_speed_m_s','l_m','alpha_rad','wet_area_m2')
INT_FIELDS=('parent_cell','component_index','zero_vertex')
BOOL_FIELDS=('limited_pressure','closed','advancing')
GEOMETRY_FIELDS=('front','front_parent_cells','component_polygon_offsets','component_polygon_vertices')


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def digest(value):return hashlib.sha256(value).hexdigest()


def validate_vectors(arrays):
    names=FLOAT_FIELDS+INT_FIELDS+BOOL_FIELDS+GEOMETRY_FIELDS
    if set(arrays)!=set(names):raise ValueError('Incomplete or ambiguous component schema')
    n=len(arrays['parent_cell'])
    if n==0:raise ValueError('Empty component state')
    for name in FLOAT_FIELDS+INT_FIELDS+BOOL_FIELDS:
        a=np.asarray(arrays[name])
        if a.shape!=(n,) or a.dtype.hasobject or not np.all(np.isfinite(a)):raise ValueError('Invalid component vector '+name)
        kinds='f' if name in FLOAT_FIELDS else 'iu' if name in INT_FIELDS else 'b'
        if a.dtype.kind not in kinds:raise ValueError('Component dtype mismatch '+name)
    keys=list(zip(arrays['parent_cell'].tolist(),arrays['component_index'].tolist()))
    if len(set(keys))!=n:raise ValueError('Duplicate component identity')
    for name in ('volume_m3','old_volume_m3','width_history_whole_parent_average_m','l_m','wet_area_m2'):
        if np.any(arrays[name]<0):raise ValueError('Negative component storage or geometry '+name)
    if np.any(arrays['wet_area_m2']==0):raise ValueError('Empty component')
    for parent in set(arrays['parent_cell'].tolist()):
        selected=arrays['parent_cell']==parent
        if np.count_nonzero(selected)>1 and (not np.all(arrays['advancing'][selected]) or np.any(arrays['closed'][selected])):
            raise ValueError('Current ABI supports advancing noncontact split tips only')
    front=np.asarray(arrays['front']);ids=np.asarray(arrays['front_parent_cells'])
    vertices=np.asarray(arrays['component_polygon_vertices']);offset=np.asarray(arrays['component_polygon_offsets'])
    if front.ndim!=2 or front.shape[1]!=4 or ids.shape!=(len(front),) or not np.all(np.isfinite(front)):
        raise ValueError('Invalid original full front')
    if vertices.ndim!=2 or vertices.shape[1]!=2 or not np.all(np.isfinite(vertices)) or offset.shape!=(n+1,) or offset.dtype.kind not in 'iu':
        raise ValueError('Invalid component polygon schema')
    if offset[0]!=0 or offset[-1]!=len(vertices) or np.any(np.diff(offset)<4):raise ValueError('Invalid component polygon offsets')
    for lo,hi in zip(offset[:-1],offset[1:]):
        if not np.array_equal(vertices[lo],vertices[hi-1]):raise ValueError('Unclosed component polygon')


def save_candidate(path,base_npz,base_schema,arrays,*,old_time,dt,new_time,lineage,source_bindings,scope):
    """Lossless original schema + component extension. No acceptance flag."""
    path=Path(path)
    if path.exists() or path.with_suffix('.json').exists():raise ValueError('Refuse overwrite of component state')
    arrays={k:np.array(v,copy=True) for k,v in arrays.items()};validate_vectors(arrays)
    if not np.isfinite(old_time) or not np.isfinite(dt) or dt<=0 or float(new_time)!=float(old_time)+float(dt):raise ValueError('Component clock mismatch')
    if not isinstance(base_npz,bytes) or not isinstance(base_schema,bytes):raise ValueError('Original full state bytes required')
    if not source_bindings or any(not isinstance(v,str) or len(v)!=64 for v in source_bindings.values()):raise ValueError('Frozen source hash bindings required')
    metadata=dict(format='offline_component_state_v63',accepted_scientific_state=False,
        original_base_npz_sha256=digest(base_npz),original_base_schema_sha256=digest(base_schema),
        time_hex=float(new_time).hex(),old_time_hex=float(old_time).hex(),dt_hex=float(dt).hex(),
        source_bindings=source_bindings,component_lineage=lineage,scope=str(scope),
        legacy_parent_pressure_is_authoritative_for_split_cells=False,
        original_base_role='Unmodified complete source state; not a solved new parent state',
        arrays={k:array_identity(v) for k,v in arrays.items()})
    metadata['state_identity_sha256']=digest(canonical(metadata))
    payload=dict(arrays,original_full_state_npz_bytes=np.frombuffer(base_npz,dtype=np.uint8),
        original_full_state_schema_bytes=np.frombuffer(base_schema,dtype=np.uint8))
    np.savez_compressed(path,**payload)
    metadata['payload_sha256']=digest(path.read_bytes())
    path.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return metadata


def read_candidate(path):
    path=Path(path);m=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if digest(path.read_bytes())!=m['payload_sha256']:raise ValueError('Component NPZ changed')
    identity=dict(m);identity.pop('payload_sha256');claim=identity.pop('state_identity_sha256')
    if digest(canonical(identity))!=claim:raise ValueError('Component schema or source binding changed')
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in m['arrays']}
        base=z['original_full_state_npz_bytes'].tobytes();schema=z['original_full_state_schema_bytes'].tobytes()
    validate_vectors(arrays)
    if {k:array_identity(v) for k,v in arrays.items()}!=m['arrays'] or digest(base)!=m['original_base_npz_sha256'] or digest(schema)!=m['original_base_schema_sha256']:
        raise ValueError('Original state or component field hash mismatch')
    old=float.fromhex(m['old_time_hex']);dt=float.fromhex(m['dt_hex']);new=float.fromhex(m['time_hex'])
    if old+dt!=new or dt<=0:raise ValueError('State clock differs')
    return m,arrays,base,schema


def supply_audit(arrays,dt,flux_matrix,certificate,*,expected_state_identity):
    """Same original supply thresholds, now binding every independent tip p.

    Local balance is reported, not assigned a new relaxed tolerance. Geometry,
    contact, nonlinear coupling and source/history acceptance remain separate.
    A supply pass alone cannot turn this sidecar into an accepted state.
    """
    validate_vectors(arrays)
    if certificate.get('state_identity_sha256')!=expected_state_identity:raise ValueError('Supply certificate belongs to another state')
    if certificate.get('array_identities')!={k:array_identity(v) for k,v in arrays.items()}:raise ValueError('Certificate does not bind all component fields')
    if certificate.get('dt_hex')!=float(dt).hex():raise ValueError('Supply certificate clock mismatch')
    operator_identity={k:array_identity(getattr(flux_matrix,k)) for k in ('data','indices','indptr')}
    operator_identity['shape']=list(flux_matrix.shape)
    if certificate.get('operator_identity')!=operator_identity:raise ValueError('Supply certificate flow operator mismatch')
    n=len(arrays['pressure_pa'])
    if flux_matrix.shape!=(n,n):raise ValueError('Wrong component flow operator')
    p=arrays['pressure_pa'];L=arrays['leakoff_m3'];cap=arrays['Carter_potential_m3'];limited=arrays['limited_pressure']
    old=arrays['old_volume_m3'];new=arrays['volume_m3'];Q=arrays['source_rate_m3_s']
    expected=float(np.sum(old)+dt*np.sum(Q)-np.sum(L));actual=float(np.sum(new))
    relative=abs(actual-expected)/max(abs(expected),1.e-12)
    excess=float(max(np.max(-L),np.max(L-cap),0.))
    error=float(np.max(np.abs(p[limited]-1.))) if np.any(limited) else 0.
    residual=(new-old)+dt*(flux_matrix@p-Q)+L
    checks=dict(finite_nonnegative_independent_pressures=bool(np.all(np.isfinite(p)) and np.all(p>=0)),
        original_global_mass_tolerance=relative<=1.e-6,original_Carter_cap=excess<=1.e-13,
        original_limited_pressure_condition=error<=.01,
        nonlimited_cells_retain_full_Carter=bool(np.array_equal(L[~limited],cap[~limited])))
    return dict(supply_checks_passed=all(checks.values()),checks=checks,
        mass_relative_error=relative,maximum_leakoff_bound_excess_m3=excess,maximum_limited_pressure_error_pa=error,
        minimum_independent_pressure_pa=float(np.min(p)),component_mass_residual_m3=residual.tolist(),
        all_original_nine_checks_completed=False,accepted_scientific_state=False,
        original_threshold_source='ssd_v15/accepted_guard.py: nonnegative p, mass 1e-6, Carter bound 1e-13m3, limited pressure 1Pa +/- .01Pa')
