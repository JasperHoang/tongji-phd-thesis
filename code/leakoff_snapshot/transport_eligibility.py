"""One transport gate shared by the formal driver and figure reader (stdlib)."""
from pathlib import Path
import hashlib
import json
import math

METHOD = 'one_way_contraction_connected_redistribution_v5'
TARGET_KG = 225.3825

def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)

def close(left,right):
    return finite(left) and finite(right) and math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-14)

def path_evidence(event):
    """Bind an arbitrary simple wet path to actual reverse-order face transfers."""
    transfers=event['transfers'];paths=event.get('redistribution_paths')
    if not isinstance(paths,list) or event.get('path_count')!=len(paths):
        return False,'connected_path_count_invalid',None
    by_id={}
    for path in paths:
        pid=path.get('path_id')
        if pid is None or pid in by_id:return False,'connected_path_id_invalid',None
        nodes=path.get('nodes')
        if not isinstance(nodes,list) or len(nodes)<2 or len(set(nodes))!=len(nodes):
            return False,'connected_path_nodes_invalid_or_cyclic',None
        hops=len(nodes)-1;root=nodes[0]
        if path.get('hop_count')!=hops:return False,'connected_hop_count_differs',None
        volume=path.get('root_transfer_m3');own=path.get('relay_own_excesses_m3');segments=path.get('segment_transfer_volumes_m3')
        if not finite(volume) or volume<=0 or not isinstance(own,list) or len(own)!=hops-1 or not all(finite(v) and v>=0 for v in own):
            return False,'connected_root_or_relay_volume_invalid',None
        expected=[];amount=volume
        for edge in range(hops):
            if edge:amount+=own[edge-1]
            expected.append(amount)
        if not isinstance(segments,list) or len(segments)!=hops or any(not close(a,b) for a,b in zip(segments,expected)):
            return False,'connected_segment_volume_not_cumulative',None
        order=[[nodes[edge],nodes[edge+1]] for edge in reversed(range(hops))]
        if path.get('execution_order')!=order:return False,'connected_execution_order_differs',None
        selected=[pair for pair in transfers if pair.get('path_id')==pid]
        if len(selected)!=hops:return False,'connected_path_transfer_count_differs',None
        root_pair=selected[-1]
        distance=0.
        for step,pair in enumerate(selected,1):
            edge=hops-step
            role='root_to_relay' if edge==0 else 'relay_release'
            if (pair.get('transfer_role'),pair.get('execution_step'),pair.get('path_edge_index'),pair.get('donor'),pair.get('receiver'))!=(role,step,edge,nodes[edge],nodes[edge+1]):
                return False,'connected_face_not_executed_in_reverse_order',None
            if not close(pair.get('volume_m3'),expected[edge]):return False,'connected_actual_segment_volume_differs',None
            if not finite(pair.get('distance_m')) or pair['distance_m']<=0:return False,'connected_segment_distance_invalid',None
            distance+=pair['distance_m']
            if pair.get('root_donor')!=root or not close(pair.get('root_width_m'),root_pair.get('donor_width_m')) or not close(pair.get('root_old_width_m'),root_pair.get('donor_old_width_m')):
                return False,'connected_root_metadata_differs',None
        if not close(path.get('path_distance_m'),distance) or not close(path.get('root_width_m'),root_pair.get('donor_width_m')) or not close(path.get('root_old_width_m'),root_pair.get('donor_old_width_m')):
            return False,'connected_path_root_or_distance_differs',None
        by_id[pid]=path
    for pair in transfers:
        role=pair.get('transfer_role')
        if role=='direct_contraction':
            if pair.get('path_id') is not None or pair.get('path_edge_index') is not None or pair.get('execution_step')!=1 or pair.get('root_donor')!=pair.get('donor'):
                return False,'direct_contraction_path_metadata_invalid',None
            if not close(pair.get('root_width_m'),pair.get('donor_width_m')) or not close(pair.get('root_old_width_m'),pair.get('donor_old_width_m')):
                return False,'direct_contraction_root_width_differs',None
        elif role in ('relay_release','root_to_relay'):
            if pair.get('path_id') not in by_id:return False,'connected_transfer_has_no_path',None
        else:return False,'unknown_transfer_role',None
        if not finite(pair.get('root_width_m')) or not finite(pair.get('root_old_width_m')) or pair['root_width_m']>=pair['root_old_width_m']:
            return False,'path_root_is_not_shrinking',None
    root_volume=sum(path['root_transfer_m3'] for path in paths)
    max_distance=max((path['path_distance_m'] for path in paths),default=0.)
    max_hops=max((path['hop_count'] for path in paths),default=0)
    if not close(event.get('path_root_volume_m3'),root_volume) or not close(event.get('max_path_distance_m'),max_distance) or event.get('max_hop_count')!=max_hops:
        return False,'connected_path_event_totals_differ',None
    return True,None,dict(count=len(paths),root_volume=root_volume,max_distance=max_distance,max_hops=max_hops)

def repair_evidence(report,folder):
    """Check emitted pair records and totals, without reopening scientific arrays."""
    folder=Path(folder)
    log=folder/'local_capacity_repair_events.jsonl'
    raw=log.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=report.get('local_capacity_repair_events_sha256'):
        return False,'repair_event_log_fingerprint_mismatch'
    saved=json.loads((folder/'local_capacity_repair_summary.json').read_bytes())
    declared=report.get('local_capacity_repair')
    if not isinstance(declared,dict) or saved!=declared:
        return False,'repair_summary_missing_or_different'
    if declared.get('method')!=METHOD or declared.get('relative_capacity_tolerance')!=1e-8:
        return False,'repair_method_or_capacity_tolerance_differs'
    totals=dict(event_count=0,paired_transfer_count=0,cumulative_transferred_volume_m3=0.,
        cumulative_donor_bridge_zero_transfer_m3=0.,cumulative_below_3dp_endpoint_transfer_m3=0.,
        cumulative_against_carrier_volume_m3=0.,cumulative_zero_carrier_volume_m3=0.,
        path_event_count=0,path_count=0,cumulative_path_root_volume_m3=0.,max_path_distance_m=0.,max_hop_count=0,
        cumulative_volume_distance_m4=0.,max_transfer_distance_m=0.,max_mass_difference_m3=0.,
        max_local_relative_excess=0.,first_event_time_s=None,last_event_time_s=None)
    diameter=report.get('particle_diameter_m')
    if not finite(diameter) or diameter<=0:return False,'repair_particle_diameter_missing'
    for line in raw.splitlines():
        if not line.strip():continue
        event=json.loads(line)
        if event.get('method')!=METHOD or event.get('finite_nonnegative') is not True:
            return False,'repair_event_method_or_particle_state_invalid'
        for key in ('time_s','mass_difference_m3','remaining_excess_m3','max_local_relative_excess','retained_solid_before_m3'):
            if not finite(event.get(key)):return False,'repair_event_nonfinite_'+key
        if not 0<=event['time_s']<=120. or abs(event['mass_difference_m3'])>1e-12 or event['remaining_excess_m3']<0:
            return False,'repair_event_time_mass_or_remaining_invalid'
        if totals['last_event_time_s'] is not None and event['time_s']<totals['last_event_time_s']-1e-8:
            return False,'repair_event_time_decreases'
        transfers=event.get('transfers')
        if not isinstance(transfers,list) or len(transfers)!=event.get('paired_transfer_count') or not transfers:
            return False,'repair_pair_count_invalid'
        path_ok,path_reason,path_totals=path_evidence(event)
        if not path_ok:return False,path_reason
        quantities=[];distance_product=[];bridge=[];below=[];distances=[];against=[]
        for pair in transfers:
            for key in ('volume_m3','distance_m','signed_carrier_q_donor_to_receiver_m3_s','donor_width_m','receiver_width_m','donor_old_width_m','receiver_remaining_capacity_m3'):
                if not finite(pair.get(key)):return False,'repair_pair_nonfinite_'+key
            signed_q=pair['signed_carrier_q_donor_to_receiver_m3_s']
            if pair['donor']==pair['receiver'] or pair['volume_m3']<=0 or pair['distance_m']<=0 or signed_q==0:
                return False,'repair_pair_direction_or_amount_invalid'
            if pair.get('against_carrier')!=(signed_q<0) or pair.get('zero_carrier') is not False:
                return False,'repair_signed_carrier_direction_not_disclosed'
            if min(pair['donor_width_m'],pair['receiver_width_m'])<=diameter or (pair['transfer_role']!='relay_release' and pair['donor_width_m']>=pair['donor_old_width_m']):
                return False,'repair_pair_not_open_shrinking_donor'
            below_three=min(pair['donor_width_m'],pair['receiver_width_m'])<3*diameter
            expected_tier=2 if signed_q<0 else (1 if below_three else 0)
            if pair.get('tier')!=expected_tier or pair.get('minimum_endpoint_below_3dp')!=below_three or pair.get('donor_bridge_zero')!=(pair['donor_width_m']<=3*diameter):
                return False,'repair_bridge_approximation_not_reported_consistently'
            if pair['receiver_remaining_capacity_m3'] < -1e-14:return False,'repair_receiver_overfilled'
            quantities.append(pair['volume_m3']);distances.append(pair['distance_m'])
            distance_product.append(pair['volume_m3']*pair['distance_m'])
            bridge.append(pair['volume_m3'] if pair['donor_bridge_zero'] else 0.)
            below.append(pair['volume_m3'] if pair['minimum_endpoint_below_3dp'] else 0.)
            against.append(pair['volume_m3'] if pair['against_carrier'] else 0.)
        emitted={'transferred_volume_m3':sum(quantities),'donor_bridge_zero_transfer_m3':sum(bridge),
            'below_3dp_endpoint_transfer_m3':sum(below),'against_carrier_volume_m3':sum(against),
            'zero_carrier_volume_m3':0.,'volume_distance_m4':sum(distance_product),'max_distance_m':max(distances)}
        if any(not close(event.get(key),value) for key,value in emitted.items()):return False,'repair_event_pair_totals_differ'
        totals['event_count']+=1;totals['paired_transfer_count']+=len(transfers)
        totals['path_event_count']+=int(path_totals['count']>0)
        totals['path_count']+=path_totals['count']
        totals['cumulative_path_root_volume_m3']+=path_totals['root_volume']
        totals['max_path_distance_m']=max(totals['max_path_distance_m'],path_totals['max_distance'])
        totals['max_hop_count']=max(totals['max_hop_count'],path_totals['max_hops'])
        for target,source in [('cumulative_transferred_volume_m3','transferred_volume_m3'),
            ('cumulative_donor_bridge_zero_transfer_m3','donor_bridge_zero_transfer_m3'),
            ('cumulative_below_3dp_endpoint_transfer_m3','below_3dp_endpoint_transfer_m3'),
            ('cumulative_against_carrier_volume_m3','against_carrier_volume_m3'),
            ('cumulative_zero_carrier_volume_m3','zero_carrier_volume_m3'),
            ('cumulative_volume_distance_m4','volume_distance_m4')]:totals[target]+=emitted[source]
        totals['max_transfer_distance_m']=max(totals['max_transfer_distance_m'],emitted['max_distance_m'])
        totals['max_mass_difference_m3']=max(totals['max_mass_difference_m3'],abs(event['mass_difference_m3']))
        totals['max_local_relative_excess']=max(totals['max_local_relative_excess'],event['max_local_relative_excess'])
        if totals['first_event_time_s'] is None:totals['first_event_time_s']=event['time_s']
        totals['last_event_time_s']=event['time_s']
    for key,value in totals.items():
        if value is None:
            if declared.get(key) is not None:return False,'repair_summary_'+key+'_differs'
        elif not close(declared.get(key),value):return False,'repair_summary_'+key+'_differs'
    fraction=declared.get('cumulative_transferred_fraction_of_final_retained')
    expected_fraction=totals['cumulative_transferred_volume_m3']/max(report['admitted_sand_kg']/2650.,1e-300)
    if not close(fraction,expected_fraction):return False,'repair_cumulative_fraction_differs'
    return True,None

def transport_gate(report,folder):
    """Keep the raw excess visible; only the named repair method uses remaining."""
    try:
        if not report or report.get('passed') is not True:return False,'transport_failed_or_missing'
        keys=('t_end_s','relative_solid_balance','planned_sand_kg','admitted_sand_kg','withheld_sand_kg','max_contraction_excess_m3')
        if not all(finite(report.get(k)) for k in keys):return False,'nonfinite_transport_result'
        method=report.get('transport_method')
        if method!=METHOD:
            return False,'unrecognized_transport_method'
        if not finite(report.get('raw_contraction_excess_m3')) or report['raw_contraction_excess_m3']!=report['max_contraction_excess_m3']:
            return False,'raw_contraction_excess_was_changed_or_missing'
        remaining=report.get('max_remaining_contraction_excess_m3')
        if not finite(remaining) or remaining<0:return False,'repair_remaining_capacity_invalid'
        ok,reason=repair_evidence(report,folder)
        if not ok:return ok,reason
        if abs(report['t_end_s']-120.)>1e-8 or report['relative_solid_balance']>1e-8 or remaining>1e-10:
            return False,'transport_time_balance_or_packing_failure'
        if abs(report['planned_sand_kg']-TARGET_KG)>1e-6:return False,'planned_mass_mismatch'
        if min(report['admitted_sand_kg'],report['withheld_sand_kg']) < -1e-8:return False,'negative_sand_mass'
        if abs(report['planned_sand_kg']-report['admitted_sand_kg']-report['withheld_sand_kg'])>1e-6:
            return False,'planned_admitted_withheld_budget_mismatch'
        return True,None
    except (KeyError,TypeError,ValueError,OSError,OverflowError) as error:
        return False,'transport_evidence_invalid: '+type(error).__name__+': '+str(error)
