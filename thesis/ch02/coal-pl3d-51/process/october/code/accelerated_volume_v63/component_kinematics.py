"""Isolated newborn-triangle kinematic hypothesis for offline review only.

The newborn corner clock comes from certified old-front/increment crossing.
The straight new chord is interpreted as a planar tip advancing at a constant
effective speed since that birth. This is an explicit local approximation,
not an equivalence claim for the full bilinear level-set trajectory.
"""
import hashlib
import numpy as np


def birth_consistent_motion(components,planes,lineage,native_parent_velocities,old_time,dt):
    if len(components)!=len(planes) or len(components)!=len(lineage['rows']):raise ValueError('Missing component history')
    velocities=np.asarray(native_parent_velocities,float).copy()
    if velocities.shape!=(len(components),) or not np.all(np.isfinite(velocities)) or np.any(velocities<=0):raise ValueError('Advancing-only positive native velocities required')
    if float(old_time).hex()!=lineage['old_time_hex'] or float(dt).hex()!=lineage['dt_hex']:raise ValueError('Wrong history time')
    parents=[x.parent_cell for x in components]
    if len(set(parents))==len(parents):
        return dict(velocities=velocities,proofs=[dict(rule='Original single-component velocities returned byte-for-byte')],
            native_single_component_path_changed=False,physical_model_reviewed=False,accepted_scientific_state=False)
    now=float(old_time)+float(dt);proofs=[]
    for i,(component,plane,row) in enumerate(zip(components,planes,lineage['rows'])):
        if row['parent_cell']!=component.parent_cell or row['component_index']!=component.component_index or hashlib.sha256(component.polygon.wkb).hexdigest()!=row['component_geometry_sha256']:
            raise ValueError('History belongs to another geometric component')
        if row['prior_component_exists']:
            proofs.append(dict(component=i,rule='unchanged original parent velocity for the inherited component',velocity_m_s=float(velocities[i])))
            continue
        birth=row['birth'];arrival=float(row['zero_arrival_s'])
        if birth is None or arrival.hex()!=birth['time_hex'] or not old_time<arrival<now or row['old_volume_m3']!=0 or row['old_pressure_pa'] is not None:
            raise ValueError('Newborn history is not a strictly new wet component')
        if len(component.polygon.exterior.coords)!=4 or plane['zero_vertex']!=row['zero_vertex'] or list(map(float,plane['zero_point']))!=birth['zero_point']:
            raise ValueError('Only a single newborn corner triangle is supported')
        l=float(plane['l']);age=now-arrival
        if not l>0 or not np.isfinite(l):raise ValueError('Invalid newborn tip distance')
        velocity=l/age
        if not velocity>0 or not np.isfinite(velocity) or now-l/velocity!=arrival:
            raise ValueError('Constant-speed kernel cannot reproduce the binary64 birth clock')
        velocities[i]=velocity
        proofs.append(dict(component=i,rule='newborn-only planar speed l/(new_time-certified_birth)',
            velocity_m_s=velocity,age_s=age,arrival_s=arrival,backprojected_arrival_s=now-l/velocity,
            existed_before_old_time=False,original_parent_velocity_m_s=float(native_parent_velocities[i]),
            full_levelset_motion_equivalence_claimed=False))
    return dict(velocities=velocities,proofs=proofs,native_single_component_path_changed=False,
        physical_model_reviewed=False,accepted_scientific_state=False)
