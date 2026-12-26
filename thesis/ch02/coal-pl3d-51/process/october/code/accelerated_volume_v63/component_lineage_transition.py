"""Stable-component history transitions for review; no scientific acceptance.

Old disconnected components retain their individual pressure and Carter
clock. A merge, split, new component, zero-vertex change, or footprint retreat
requires an explicit geometric history construction and is rejected here.
"""
import hashlib
import numpy as np
from component_history import array_identity


def retain_component_lineage(old_components,new_components,new_planes,previous_arrays,
        *,previous_time,dt,previous_state_identity,global_leakoff_total):
    required=('parent_cell','component_index','volume_m3','pressure_pa','leakoff_m3',
        'zero_arrival_s','width_history_whole_parent_average_m','zero_vertex','closed')
    n=len(old_components)
    if any(k not in previous_arrays or np.asarray(previous_arrays[k]).shape!=(n,) for k in required):
        raise ValueError('Complete previous per-component fields required')
    if len(new_components)!=len(new_planes) or not np.isfinite(previous_time) or not np.isfinite(dt) or dt<=0:
        raise ValueError('Invalid lineage clock or geometry')
    if not isinstance(previous_state_identity,str) or len(previous_state_identity)!=64:
        raise ValueError('Exact previous component state identity required')
    if not np.isfinite(global_leakoff_total) or global_leakoff_total<0:raise ValueError('Original global Carter history required')
    for k in required:
        if not np.all(np.isfinite(previous_arrays[k])):raise ValueError('Previous component state is not finite: '+k)
    if np.any(previous_arrays['volume_m3']<0) or np.any(previous_arrays['pressure_pa']<0) or np.any(previous_arrays['leakoff_m3']<0):
        raise ValueError('An inadmissible trial cannot become a previous component history')
    seen=set();rows=[];predecessors=[]
    for component,plane in zip(new_components,new_planes):
        matches=[i for i,old in enumerate(old_components) if old.parent_cell==component.parent_cell and old.polygon.intersection(component.polygon).area>0]
        if len(matches)!=1:raise ValueError('Merge or newborn requires an explicit, audited Carter history map')
        i=matches[0];old=old_components[i]
        if i in seen or not component.polygon.covers(old.polygon):raise ValueError('Split or retreat of a previous component is unsupported')
        seen.add(i);predecessors.append(i)
        if (int(previous_arrays['parent_cell'][i])!=old.parent_cell or int(previous_arrays['component_index'][i])!=old.component_index
                or plane['parent_cell']!=component.parent_cell or plane['component_index']!=component.component_index
                or int(previous_arrays['zero_vertex'][i])!=int(plane['zero_vertex'])):
            raise ValueError('Component descriptor or Carter zero vertex changed')
        rows.append(dict(parent_cell=component.parent_cell,component_index=component.component_index,
            prior_component_exists=True,prior_component_index=old.component_index,
            old_volume_m3=float(previous_arrays['volume_m3'][i]),old_pressure_pa=float(previous_arrays['pressure_pa'][i]),
            old_last_leakoff_m3=float(previous_arrays['leakoff_m3'][i]),zero_arrival_s=float(previous_arrays['zero_arrival_s'][i]),
            width_history_whole_parent_average_m=float(previous_arrays['width_history_whole_parent_average_m'][i]),
            old_closed=bool(previous_arrays['closed'][i]),birth=None,
            old_component_geometry_sha256=hashlib.sha256(old.polygon.wkb).hexdigest(),
            component_geometry_sha256=hashlib.sha256(component.polygon.wkb).hexdigest()))
    if len(seen)!=n:raise ValueError('A previous wet component or its history was lost')
    return dict(previous_state_identity_sha256=previous_state_identity,old_time_s=float(previous_time),
        old_time_hex=float(previous_time).hex(),dt_s=float(dt),dt_hex=float(dt).hex(),
        previous_field_identities={k:array_identity(previous_arrays[k]) for k in required},
        inherited_global_LkOffTotal_m3=float(global_leakoff_total),rows=rows,predecessors=predecessors,
        original_nine_check_acceptance_audit_still_required=True,accepted_scientific_state=False)
