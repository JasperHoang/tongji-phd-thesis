"""Explicit wet-grid-connected redistribution on immutable hydraulic history.

This is an additional numerical particle-bed rearrangement approximation, not
the inherited advective/settling constitutive law and not mechanical feedback.
No aperture, maximum packing, source term, or fluid flux is changed.
"""
from pathlib import Path
import json
import heapq
import numpy as np

METHOD = 'one_way_contraction_connected_redistribution_v5'
RELATIVE_CAPACITY_TOLERANCE = 1e-8


def over_capacity(solid, capacity):
    return solid > capacity*(1.+RELATIVE_CAPACITY_TOLERANCE)


def make_frame(time_s, old_width, width, area, i, j, q, active, x, depth, hx, hy):
    raw_active=np.asarray(active)
    if raw_active.dtype.kind=='b':
        if raw_active.shape!=width.shape:
            raise RuntimeError('Active boolean mask does not match full hydraulic width shape')
        active_mask=raw_active.copy()
    else:
        if raw_active.ndim!=1 or raw_active.dtype.kind not in 'iu' or np.any(raw_active<0) or np.any(raw_active>=len(width)):
            raise RuntimeError('Actual active-cell index list is invalid')
        active_mask=np.zeros(width.shape,dtype=bool)
        active_mask[raw_active]=True
    if old_width.shape!=width.shape or x.shape!=width.shape or depth.shape!=width.shape:
        raise RuntimeError('Full hydraulic arrays do not share global cell indexing')
    if i.shape!=j.shape or i.shape!=q.shape or np.any(i<0) or np.any(j<0) or np.any(i>=len(width)) or np.any(j>=len(width)):
        raise RuntimeError('Actual EHL edges do not share valid global cell indexing')
    return dict(time_s=float(time_s), old_width=old_width.copy(), width=width.copy(),
        area=float(area), i=i, j=j, q=q, active=active_mask, x=x, depth=depth,
        hx=float(hx), hy=float(hy))


def _connected_release(work, capacity, frame, root, diameter, path_offset):
    """Find nearest actual wet-grid capacity and release relays far-end first.

    Distance is the sum of actual 0.5/1 m shared-face separations. There is no
    prescribed hop cap. Carrier reversal is recorded per segment; q=0, dry or
    particle-sized throats are never crossed. No nonadjacent direct transfer.
    """
    width=frame['width'];active=frame['active'];i,j,q=frame['i'],frame['j'],frame['q']
    x,depth=frame['x'],frame['depth'];paths=[];records=[];neighbor_cache={}
    def neighbors(donor):
        if donor in neighbor_cache:return neighbor_cache[donor]
        found=[]
        for face in np.flatnonzero(((i==donor)|(j==donor))&(q!=0)):
            receiver=int(j[face] if i[face]==donor else i[face])
            if not active[donor] or not active[receiver] or min(width[donor],width[receiver])<=diameter:continue
            dx=abs(float(x[donor]-x[receiver]));dy=abs(float(depth[donor]-depth[receiver]))
            adjacent=((np.isclose(dx,frame['hx'],rtol=0,atol=1e-8) and dy<1e-8) or
                      (np.isclose(dy,frame['hy'],rtol=0,atol=1e-8) and dx<1e-8))
            if not adjacent:raise RuntimeError('Connected route contains a nonadjacent EHL edge')
            signed=float(q[face] if i[face]==donor else -q[face])
            tier=(0 if min(width[donor],width[receiver])>=3*diameter else 1) if signed>0 else 2
            found.append((receiver,signed,float(np.hypot(dx,dy)),tier))
        neighbor_cache[donor]=found
        return found
    def transfer(donor,receiver,volume,signed,distance,tier,path_id,role,step,edge_index):
        if volume<=0 or volume>work[donor]+1e-16 or volume>capacity[receiver]-work[receiver]+1e-16:
            raise RuntimeError('Connected transfer lacks solid or receiving capacity')
        work[donor]-=volume;work[receiver]+=volume
        if work[donor]<0 or work[receiver]>capacity[receiver]+1e-16:
            raise RuntimeError('Connected transfer violated positivity or receiving capacity')
        return dict(donor=int(donor),receiver=int(receiver),volume_m3=float(volume),distance_m=distance,
            signed_carrier_q_donor_to_receiver_m3_s=signed,against_carrier=bool(signed<0),zero_carrier=False,
            donor_width_m=float(width[donor]),receiver_width_m=float(width[receiver]),
            donor_old_width_m=float(frame['old_width'][donor]),tier=tier,
            donor_bridge_zero=bool(width[donor]<=3*diameter),
            minimum_endpoint_below_3dp=bool(min(width[donor],width[receiver])<3*diameter),
            receiver_remaining_capacity_m3=float(capacity[receiver]-work[receiver]),
            transfer_role=role,root_donor=int(root),root_old_width_m=float(frame['old_width'][root]),
            root_width_m=float(width[root]),path_id=path_id,execution_step=step,path_edge_index=edge_index)
    while over_capacity(work[[root]],capacity[[root]])[0]:
        needed=float(work[root]-capacity[root]);queue=[(0.,(int(root),),())];visited=set();chosen=None
        # Dijkstra traversal of the actual shared-face graph. A node is visited
        # at its shortest physical distance, and every returned path is simple.
        while queue:
            distance,nodes,edges=heapq.heappop(queue);end=nodes[-1]
            if end in visited:continue
            visited.add(end)
            if len(nodes)>2:
                extras=[max(0.,float(work[k]-capacity[k])) for k in nodes[1:-1]]
                cumulative=0.;maximum=needed
                for middle,extra in zip(nodes[1:-1],extras):
                    cumulative+=extra
                    maximum=min(maximum,max(0.,float(work[middle])-cumulative))
                maximum=min(maximum,max(0.,float(capacity[end]-work[end])-cumulative))
                if maximum>max(float(np.spacing(work[root]))*8,0.):
                    chosen=(distance,nodes,edges,maximum,extras);break
            for receiver,signed,length,tier in neighbors(end):
                if receiver in visited or receiver in nodes:continue
                heapq.heappush(queue,(distance+length,nodes+(receiver,),edges+((signed,length,tier),)))
        if chosen is None:break
        distance,nodes,edges,amount,extras=chosen
        path_id=f'{root}:{path_offset+len(paths)}';hops=len(edges)
        segment_amounts=[amount];cumulative=amount
        for extra in extras:
            cumulative+=extra;segment_amounts.append(cumulative)
        execution=[]
        for order,edge_index in enumerate(range(hops-1,-1,-1),1):
            donor,receiver=nodes[edge_index],nodes[edge_index+1]
            signed,length,tier=edges[edge_index]
            role='root_to_relay' if edge_index==0 else 'relay_release'
            records.append(transfer(donor,receiver,segment_amounts[edge_index],signed,length,tier,path_id,role,order,edge_index))
            execution.append([int(donor),int(receiver)])
        paths.append(dict(path_id=path_id,nodes=list(nodes),root_transfer_m3=amount,
            relay_own_excesses_m3=extras,segment_transfer_volumes_m3=segment_amounts,
            hop_count=hops,path_distance_m=distance,execution_order=execution,
            root_old_width_m=float(frame['old_width'][root]),root_width_m=float(width[root])))
    return records,paths

def repair(solid, frame, phi_m, diameter, phase):
    """Return the identical array if no guard triggers; otherwise pair transfers.

    A frame must describe the actual substep ending at the particle state's time.
    Its q is the unchanged accepted EHL interval flux used for that substep.
    Only shrinking donors and open adjacent endpoints are eligible. Prefer
    outward carrier flow above 3dp, then outward flow below 3dp. A final tier
    permits explicit contraction extrusion against the carrier direction.
    Both apertures must exceed one particle diameter; zero carrier q is refused.
    If immediate neighbors cannot contain the excess, search their actual wet
    component by physical distance and release passive relays far-end first.
    """
    width=frame['width']; capacity=phi_m*frame['area']*width
    if not np.isfinite(solid).all() or not np.isfinite(capacity).all() or np.any(solid < -1e-14):
        raise RuntimeError('Nonfinite or negative particle state before local capacity repair')
    bad=over_capacity(solid,capacity)
    if not np.any(bad):
        return solid, None
    old_width=frame['old_width']; i,j,q=frame['i'],frame['j'],frame['q']
    if not np.isfinite(q).all():
        raise RuntimeError('Nonfinite actual EHL flow in local capacity repair')
    active=frame['active']; x=frame['x']; depth=frame['depth']
    work=solid.copy(); transfers=[];redistribution_paths=[]
    before=float(work.sum())
    donors=np.flatnonzero(bad)
    original_excess=np.maximum(work-capacity,0)
    pending=sorted(donors,key=lambda k:(-float(original_excess[k]),int(k)))
    while pending:
        excess_before_pass=float(np.maximum(work-capacity,0).sum())
        remaining=[]
        for donor in pending:
            if not over_capacity(work[[donor]],capacity[[donor]])[0]:continue
            if not active[donor] or width[donor] <= diameter or not width[donor] < old_width[donor]:
                raise RuntimeError(f'Local capacity repair has no eligible shrinking wet donor: {donor}')
            faces=np.flatnonzero(((i==donor)|(j==donor))&(q!=0))
            eligible=[]
            for face in faces:
                receiver=int(j[face] if i[face]==donor else i[face])
                dx=abs(float(x[donor]-x[receiver]));dy=abs(float(depth[donor]-depth[receiver]))
                adjacent=((np.isclose(dx,frame['hx'],rtol=0,atol=1e-8) and dy<1e-8) or
                          (np.isclose(dy,frame['hy'],rtol=0,atol=1e-8) and dx<1e-8))
                if not adjacent:
                    raise RuntimeError('Actual EHL edge is not a shared adjacent cell face')
                if not active[receiver] or width[receiver] <= diameter:
                    continue
                # Prefer faces above the original collective bridge threshold at
                # both endpoints. The fallback is explicitly recorded, never hidden.
                signed_q=float(q[face] if i[face]==donor else -q[face])
                tier=(0 if min(width[donor],width[receiver]) >= 3*diameter else 1) if signed_q>0 else 2
                distance=float(np.hypot(dx,dy))
                eligible.append((tier,distance if tier==2 else 0.,-abs(signed_q),receiver,int(face),distance,signed_q))
            for tier,near_priority,negative_q,receiver,face,distance,signed_q in sorted(eligible):
                need=max(0.,float(work[donor]-capacity[donor]))
                free=max(0.,float(capacity[receiver]-work[receiver]))
                amount=min(need,free)
                if amount<=0:continue
                work[donor]-=amount;work[receiver]+=amount
                transfers.append(dict(donor=int(donor),receiver=receiver,volume_m3=amount,
                    distance_m=distance,signed_carrier_q_donor_to_receiver_m3_s=signed_q,
                    against_carrier=bool(signed_q<0),zero_carrier=bool(signed_q==0),
                    donor_width_m=float(width[donor]),receiver_width_m=float(width[receiver]),
                    donor_old_width_m=float(old_width[donor]),tier=tier,
                    donor_bridge_zero=bool(width[donor]<=3*diameter),
                    minimum_endpoint_below_3dp=bool(min(width[donor],width[receiver])<3*diameter),
                    receiver_remaining_capacity_m3=float(capacity[receiver]-work[receiver]),
                    transfer_role='direct_contraction',root_donor=int(donor),
                    root_old_width_m=float(old_width[donor]),root_width_m=float(width[donor]),
                    path_id=None,execution_step=1,path_edge_index=None))
                if not over_capacity(work[[donor]],capacity[[donor]])[0]:break
            if over_capacity(work[[donor]],capacity[[donor]])[0]:
                extra_records,paths=_connected_release(work,capacity,frame,int(donor),diameter,len(redistribution_paths))
                transfers.extend(extra_records);redistribution_paths.extend(paths)
            if over_capacity(work[[donor]],capacity[[donor]])[0]:
                remaining.append(int(donor))
        if remaining and float(np.maximum(work-capacity,0).sum())>=excess_before_pass:
            raise RuntimeError(f'The nearest-path search found no further conservative redistribution for contracting cells {remaining}; this is not a proof of global component infeasibility')
        pending=remaining
    difference=float(work.sum()-before)
    if abs(difference)>1e-12 or not np.isfinite(work).all() or np.any(work<0) or np.any(over_capacity(work,capacity)):
        raise RuntimeError('Local capacity repair failed conservation, positivity or packing checks')
    event=dict(method=METHOD,phase=phase,time_s=frame['time_s'],
        donor_count=len(donors),excess_before_m3=float(original_excess.sum()),
        max_local_relative_excess=float(np.max(np.divide(original_excess,capacity,out=np.zeros_like(capacity),where=capacity>0))),
        retained_solid_before_m3=before,paired_transfer_count=len(transfers),
        transferred_volume_m3=sum(v['volume_m3'] for v in transfers),
        donor_bridge_zero_transfer_m3=sum(v['volume_m3'] for v in transfers if v['donor_bridge_zero']),
        below_3dp_endpoint_transfer_m3=sum(v['volume_m3'] for v in transfers if v['minimum_endpoint_below_3dp']),
        against_carrier_volume_m3=sum(v['volume_m3'] for v in transfers if v['against_carrier']),
        zero_carrier_volume_m3=sum(v['volume_m3'] for v in transfers if v['zero_carrier']),
        redistribution_paths=redistribution_paths,path_count=len(redistribution_paths),
        path_root_volume_m3=sum(v['root_transfer_m3'] for v in redistribution_paths),
        max_path_distance_m=max((v['path_distance_m'] for v in redistribution_paths),default=0.),
        max_hop_count=max((v['hop_count'] for v in redistribution_paths),default=0),
        max_distance_m=max((v['distance_m'] for v in transfers),default=0.),
        volume_distance_m4=sum(v['volume_m3']*v['distance_m'] for v in transfers),
        mass_difference_m3=difference,remaining_excess_m3=float(np.maximum(work-capacity,0).sum()),
        finite_nonnegative=True,transfers=transfers)
    return work,event


class RepairLog:
    def __init__(self,output):
        self.path=Path(output)/'local_capacity_repair_events.jsonl'
        self.summary=dict(method=METHOD,event_count=0,paired_transfer_count=0,
            cumulative_transferred_volume_m3=0.,cumulative_donor_bridge_zero_transfer_m3=0.,
            cumulative_below_3dp_endpoint_transfer_m3=0.,cumulative_volume_distance_m4=0.,
            cumulative_against_carrier_volume_m3=0.,cumulative_zero_carrier_volume_m3=0.,
            path_event_count=0,path_count=0,cumulative_path_root_volume_m3=0.,max_path_distance_m=0.,max_hop_count=0,
            max_transfer_distance_m=0.,max_mass_difference_m3=0.,max_local_relative_excess=0.,
            first_event_time_s=None,last_event_time_s=None,
            relative_capacity_tolerance=RELATIVE_CAPACITY_TOLERANCE,
            scope='Explicit conservative redistribution on the actual wet connected grid: one-hop first, nearest-capacity simple paths with far-end-first relay release only if one-hop is insufficient; recorded against-carrier motion; immutable hydraulic widths/fluxes; not the original particle closure or coupled contact mechanics.')
        self.path.open('x',encoding='utf-8').close()

    def record(self,event):
        if event is None:return
        with self.path.open('a',encoding='utf-8',newline='') as stream:
            stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        s=self.summary;s['event_count']+=1;s['paired_transfer_count']+=event['paired_transfer_count']
        s['path_event_count']+=int(event['path_count']>0)
        s['path_count']+=event['path_count']
        s['cumulative_path_root_volume_m3']+=event['path_root_volume_m3']
        s['max_path_distance_m']=max(s['max_path_distance_m'],event['max_path_distance_m'])
        s['max_hop_count']=max(s['max_hop_count'],event['max_hop_count'])
        for target,source in [('cumulative_transferred_volume_m3','transferred_volume_m3'),
            ('cumulative_donor_bridge_zero_transfer_m3','donor_bridge_zero_transfer_m3'),
            ('cumulative_below_3dp_endpoint_transfer_m3','below_3dp_endpoint_transfer_m3'),
            ('cumulative_against_carrier_volume_m3','against_carrier_volume_m3'),
            ('cumulative_zero_carrier_volume_m3','zero_carrier_volume_m3'),
            ('cumulative_volume_distance_m4','volume_distance_m4')]:s[target]+=event[source]
        s['max_transfer_distance_m']=max(s['max_transfer_distance_m'],event['max_distance_m'])
        s['max_mass_difference_m3']=max(s['max_mass_difference_m3'],abs(event['mass_difference_m3']))
        s['max_local_relative_excess']=max(s['max_local_relative_excess'],event['max_local_relative_excess'])
        if s['first_event_time_s'] is None:s['first_event_time_s']=event['time_s']
        s['last_event_time_s']=event['time_s']
