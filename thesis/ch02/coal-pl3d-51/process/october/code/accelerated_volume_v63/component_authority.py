"""Offline component checkpoint authority boundary, not a runtime resumer.

Independent component pressure/history are authoritative. A legacy scalar
parent pressure cannot silently replace them. The current candidate format
cannot pass the runtime gate regardless of internally consistent fields.
"""
from io import BytesIO
from types import SimpleNamespace
import hashlib,json
import numpy as np
from component_state import read_candidate,canonical,digest
from component_history import array_identity


def _attribute(schema,fields,name):
    spec=schema['attributes'][name]
    if spec['kind'] in ('array','numpy_scalar'):
        a=np.asarray(fields[spec['key']])
        if a.dtype.str!=spec['dtype'] or list(a.shape)!=spec['shape'] or hashlib.sha256(a.tobytes()).hexdigest()!=spec['sha256_bytes']:
            raise ValueError('Embedded original field schema differs: '+name)
        return a.copy()
    if spec['kind']=='float':return float.fromhex(spec['hex'])
    if spec['kind']=='literal':return spec['value']
    raise ValueError('Unsupported original source attribute: '+name)


def restore_offline_authority(path,*,previous_authority=None):
    """Load every component and its original full source; reject mixed lineage.

    This provides a coordinate snapshot for offline adapters. It is explicitly
    not an accepted fracture, original-nine-check receipt, or valid formal
    continuation source. No averaging of split pressures or exposure clocks.
    """
    metadata,arrays,base,schema_bytes=read_candidate(path)
    if metadata.get('format')!='offline_component_state_v63' or metadata.get('accepted_scientific_state') is not False:
        raise ValueError('Only unaccepted offline component candidates supported')
    schema=json.loads(schema_bytes)
    with np.load(BytesIO(base),allow_pickle=False) as z:
        source_time=float(_attribute(schema,z,'time'))
        source_crack=np.asarray(_attribute(schema,z,'EltCrack'),int)
        source_width=np.asarray(_attribute(schema,z,'w'))
        source_total=float(np.asarray(_attribute(schema,z,'LkOffTotal')).sum())
        mesh_schema=schema['attributes']['mesh']
        area=float(_attribute(mesh_schema,z,'EltArea'))
        count=int(_attribute(mesh_schema,z,'NumberOfElts'))
        hx=float(_attribute(mesh_schema,z,'hx'));hy=float(_attribute(mesh_schema,z,'hy'))
    if not np.isfinite(area) or area<=0 or count!=len(source_width):
        raise ValueError('Original physical mesh/storage schema mismatch')
    parents=np.asarray(arrays['parent_cell'],int)
    if np.any((parents<0)|(parents>=count)):
        raise ValueError('Component parent outside original physical mesh')
    required=np.union1d(source_crack,np.flatnonzero(source_width>0))
    if np.setdiff1d(required,parents).size:
        raise ValueError('A partial component sidecar cannot be a full authority snapshot')
    old_time=float.fromhex(metadata['old_time_hex']);new_time=float.fromhex(metadata['time_hex'])
    lineage=metadata['component_lineage']
    if old_time==source_time:
        if previous_authority is not None:
            raise ValueError('Unexpected previous component branch at source migration')
        global_before=source_total
        migrated=np.zeros(count)
        np.add.at(migrated,parents,arrays['old_volume_m3'])
        if not np.array_equal(migrated,source_width*area):
            raise ValueError('Original per-parent source storage was not fully retained')
    else:
        if previous_authority is None:
            raise ValueError('Later component state requires its exact previous authority')
        prev=previous_authority
        bound=dict(prev.metadata);bound.pop('payload_sha256');claim=bound.pop('state_identity_sha256')
        if (digest(canonical(bound))!=claim
                or {k:array_identity(v) for k,v in prev.arrays.items()}!=prev.metadata['arrays']
                or digest(prev.original_full_state_bytes)!=prev.metadata['original_base_npz_sha256']
                or digest(prev.original_full_schema_bytes)!=prev.metadata['original_base_schema_sha256']):
            raise ValueError('Previous in-memory authority was modified after loading')
        expected_previous_total=prev.metadata['component_lineage']['inherited_global_LkOffTotal_m3']+float(np.sum(prev.arrays['leakoff_m3']))
        if prev.global_leakoff_total_m3!=expected_previous_total:
            raise ValueError('Previous in-memory global Carter total changed')
        if (lineage.get('previous_state_identity_sha256')!=prev.metadata['state_identity_sha256']
                or old_time.hex()!=prev.metadata['time_hex']
                or metadata['original_base_npz_sha256']!=prev.metadata['original_base_npz_sha256']
                or metadata['original_base_schema_sha256']!=prev.metadata['original_base_schema_sha256']):
            raise ValueError('Previous state/source/time branch differs')
        for name,identity in lineage.get('previous_field_identities',{}).items():
            if name not in prev.arrays or identity!=array_identity(prev.arrays[name]):
                raise ValueError('Previous component field changed: '+name)
        needed=('parent_cell','component_index','volume_m3','pressure_pa','leakoff_m3',
                'zero_arrival_s','width_history_whole_parent_average_m','zero_vertex','closed')
        if set(lineage.get('previous_field_identities',{}))!=set(needed):
            raise ValueError('Complete previous component field identity required')
        predecessor=np.asarray(lineage.get('predecessors'),int)
        if predecessor.shape!=parents.shape or sorted(predecessor.tolist())!=list(range(len(prev.arrays['parent_cell']))):
            raise ValueError('Stable continuation requires each previous component exactly once')
        for current_name,previous_name in (('old_volume_m3','volume_m3'),('zero_arrival_s','zero_arrival_s')):
            if not np.array_equal(arrays[current_name],prev.arrays[previous_name][predecessor]):
                raise ValueError('Component storage/exposure was remapped incorrectly')
        if not np.array_equal(parents,prev.arrays['parent_cell'][predecessor]):
            raise ValueError('Previous component moved to a different parent')
        global_before=prev.global_leakoff_total_m3
    if lineage.get('inherited_global_LkOffTotal_m3')!=global_before:
        raise ValueError('Cumulative Carter history reset or changed')
    if np.any(arrays['pressure_pa']<0) or np.any(arrays['leakoff_m3']<0):
        raise ValueError('Inadmissible trial cannot supply a history snapshot')
    if np.any(arrays['zero_arrival_s']>new_time):
        raise ValueError('Exposure clock lies in the future')
    if np.any(arrays['width_history_whole_parent_average_m']<arrays['volume_m3']/area):
        raise ValueError('Width history lost the current component maximum')
    if previous_authority is not None:
        predecessor=np.asarray(lineage['predecessors'],int)
        if np.any(arrays['width_history_whole_parent_average_m']<previous_authority.arrays['width_history_whole_parent_average_m'][predecessor]):
            raise ValueError('Width history decreased across component continuation')
    n=len(parents)
    coordinate=SimpleNamespace(w=arrays['volume_m3'].copy()/area,pFluid=arrays['pressure_pa'].copy(),
       wHist=arrays['width_history_whole_parent_average_m'].copy(),LkOff=arrays['leakoff_m3'].copy(),
       TarrvlZrVrtx=arrays['zero_arrival_s'].copy(),time=new_time,EltCrack=np.arange(n),
       closed=np.flatnonzero(arrays['closed']),mesh=SimpleNamespace(NumberOfElts=n,EltArea=area,hx=hx,hy=hy),
       LkOffTotal=global_before+float(np.sum(arrays['leakoff_m3'])),
       physical_old_pressure_defined=np.ones(n,dtype=bool),
       accepted_scientific_state=False,scope='Offline authoritative independent-component coordinates only')
    parent_width=np.zeros(count);parent_leakoff=np.zeros(count);parent_pressure=np.full(count,np.nan)
    np.add.at(parent_width,parents,coordinate.w);np.add.at(parent_leakoff,parents,coordinate.LkOff)
    for parent in np.unique(parents):
        ids=np.flatnonzero(parents==parent)
        if len(ids)==1:parent_pressure[parent]=coordinate.pFluid[ids[0]]
    return SimpleNamespace(metadata=metadata,arrays=arrays,coordinate=coordinate,
        global_leakoff_total_m3=coordinate.LkOffTotal,original_full_state_bytes=base,original_full_schema_bytes=schema_bytes,
        parent_width=parent_width,parent_last_leakoff=parent_leakoff,
        nonauthoritative_parent_pressure=parent_pressure,
        original_nine_checks_completed=False,accepted_scientific_state=False)


def require_runtime_accepted(authority):
    """Fail closed until a separately reviewed accepted component format exists."""
    raise ValueError('Offline candidate authority lacks original nine-check acceptance and complete runtime motion/contact integration')
